#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <omp.h>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <algorithm>

// ─────────────────────────────────────────────
// 1. NAIVE MATRIX MULTIPLICATION
// ─────────────────────────────────────────────
void naive_matmul(float *C, float *A, float *B, uint32_t m, uint32_t n, uint32_t p) {
    for (uint32_t i = 0; i < m * p; i++) C[i] = 0.0f;
    for (uint32_t i = 0; i < m; i++)
        for (uint32_t k = 0; k < n; k++)
            for (uint32_t j = 0; j < p; j++)
                C[i * p + j] += A[i * n + k] * B[k * p + j];
}

// ─────────────────────────────────────────────
// 2. CACHE-OPTIMIZED BLOCKED MATRIX MULTIPLICATION
// ─────────────────────────────────────────────
void blocked_matmul(float *C, float *A, float *B,
                    uint32_t m, uint32_t n, uint32_t p, int block_size = 64) {
    for (uint32_t i = 0; i < m * p; i++) C[i] = 0.0f;
    for (int ii = 0; ii < (int)m; ii += block_size)
        for (int jj = 0; jj < (int)p; jj += block_size)
            for (int kk = 0; kk < (int)n; kk += block_size)
                for (int i = ii; i < std::min(ii + block_size, (int)m); i++)
                    for (int k = kk; k < std::min(kk + block_size, (int)n); k++)
                        for (int j = jj; j < std::min(jj + block_size, (int)p); j++)
                            C[i * p + j] += A[i * n + k] * B[k * p + j];
}

// ─────────────────────────────────────────────
// 3. PARALLEL MATRIX MULTIPLICATION (OpenMP)
// ─────────────────────────────────────────────
void parallel_matmul(float *C, float *A, float *B,
                     uint32_t m, uint32_t n, uint32_t p) {
    for (uint32_t i = 0; i < m * p; i++) C[i] = 0.0f;
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < (int)m; i++)
        for (int k = 0; k < (int)n; k++)
            for (int j = 0; j < (int)p; j++)
                C[i * p + j] += A[i * n + k] * B[k * p + j];
}

// ─────────────────────────────────────────────
// 4. READ MATRIX — supports both formats:
//    TEXT:   first line "rows cols", then float values
//    BINARY: first 8 bytes uint32_t rows+cols, then raw floats
// ─────────────────────────────────────────────
float* read_matrix(const std::string &filename, uint32_t &rows, uint32_t &cols) {
    // First try to open and detect format
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        exit(1);
    }

    // Try reading first line as text "rows cols"
    std::string firstline;
    std::getline(file, firstline);
    std::istringstream iss(firstline);
    uint32_t r, c;

    if (iss >> r >> c) {
        // TEXT FORMAT: "rows cols\nval val val..."
        rows = r;
        cols = c;
        float *matrix = new float[rows * cols];
        uint32_t count = 0;
        float val;
        // Read remaining values from rest of file
        while (count < rows * cols && file >> val) {
            matrix[count++] = val;
        }
        // Also try values on the first line after rows/cols
        // (some files have everything on one line or mixed)
        if (count < rows * cols) {
            // Try leftover on first line
            while (count < rows * cols && iss >> val) {
                matrix[count++] = val;
            }
        }
        file.close();
        if (count != rows * cols) {
            std::cerr << "Warning: expected " << rows * cols
                      << " values but got " << count
                      << " in " << filename << std::endl;
        }
        return matrix;
    }

    // BINARY FORMAT fallback
    file.close();
    std::ifstream bfile(filename, std::ios::binary);
    if (!bfile.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        exit(1);
    }
    bfile.read(reinterpret_cast<char*>(&rows), sizeof(uint32_t));
    bfile.read(reinterpret_cast<char*>(&cols), sizeof(uint32_t));
    float *matrix = new float[rows * cols];
    bfile.read(reinterpret_cast<char*>(matrix), rows * cols * sizeof(float));
    bfile.close();
    return matrix;
}

// ─────────────────────────────────────────────
// 5. WRITE MATRIX — text format to match input
// ─────────────────────────────────────────────
void write_matrix(const std::string &filename, float *matrix,
                  uint32_t rows, uint32_t cols) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file for writing: " << filename << std::endl;
        exit(1);
    }
    file << rows << " " << cols << "\n";
    for (uint32_t i = 0; i < rows; i++) {
        for (uint32_t j = 0; j < cols; j++) {
            file << matrix[i * cols + j];
            if (j < cols - 1) file << " ";
        }
        file << "\n";
    }
    file.close();
}

// ─────────────────────────────────────────────
// 6. VALIDATE RESULT
// ─────────────────────────────────────────────
bool validate_result(const std::string &result_file, const std::string &reference_file) {
    uint32_t res_rows, res_cols;
    float *result = read_matrix(result_file, res_rows, res_cols);

    uint32_t ref_rows, ref_cols;
    float *reference = read_matrix(reference_file, ref_rows, ref_cols);

    if (res_rows != ref_rows || res_cols != ref_cols) {
        std::cerr << "Validation error: dimension mismatch ("
                  << res_rows << "x" << res_cols << " vs "
                  << ref_rows << "x" << ref_cols << ")" << std::endl;
        delete[] result;
        delete[] reference;
        return false;
    }

    const float epsilon = 1e-1f; // relaxed for text float precision
    bool passed = true;
    for (uint32_t i = 0; i < res_rows * res_cols; i++) {
        if (std::fabs(result[i] - reference[i]) > epsilon) {
            std::cerr << "Validation error at index " << i
                      << ": got " << result[i]
                      << ", expected " << reference[i] << std::endl;
            passed = false;
            break;
        }
    }

    delete[] result;
    delete[] reference;
    return passed;
}

// ─────────────────────────────────────────────
// MAIN
// ─────────────────────────────────────────────
int main(int argc, char *argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <case_number>" << std::endl;
        return 1;
    }

    int case_number = std::atoi(argv[1]);
    if (case_number < 0 || case_number > 9) {
        std::cerr << "Case number must be between 0 and 9" << std::endl;
        return 1;
    }

    std::string folder         = "data/" + std::to_string(case_number) + "/";
    std::string input0_file    = folder + "input0.raw";
    std::string input1_file    = folder + "input1.raw";
    std::string result_file    = folder + "result.raw";
    std::string reference_file = folder + "output.raw";

    // Read matrix A (m x n)
    uint32_t m, n_A;
    float *A = read_matrix(input0_file, m, n_A);
    uint32_t n = n_A;

    // Read matrix B (n x p)
    uint32_t n_B, p;
    float *B = read_matrix(input1_file, n_B, p);

    if (n != n_B) {
        std::cerr << "Dimension mismatch: A is " << m << "x" << n
                  << " but B is " << n_B << "x" << p << std::endl;
        delete[] A;
        delete[] B;
        return 1;
    }

    std::cout << "Matrices loaded: A(" << m << "x" << n
              << ") * B(" << n_B << "x" << p << ")\n";

    float *C_naive    = new float[m * p];
    float *C_blocked  = new float[m * p];
    float *C_parallel = new float[m * p];

    // ── NAIVE ──
    double start_time = omp_get_wtime();
    naive_matmul(C_naive, A, B, m, n, p);
    double naive_time = omp_get_wtime() - start_time;

    write_matrix(result_file, C_naive, m, p);
    bool naive_correct = validate_result(result_file, reference_file);
    std::cout << "Naive    : " << (naive_correct ? "PASSED" : "FAILED")
              << "  time=" << naive_time << "s\n";

    // ── BLOCKED ──
    start_time = omp_get_wtime();
    blocked_matmul(C_blocked, A, B, m, n, p, 64);
    double blocked_time = omp_get_wtime() - start_time;

    write_matrix(result_file, C_blocked, m, p);
    bool blocked_correct = validate_result(result_file, reference_file);
    std::cout << "Blocked  : " << (blocked_correct ? "PASSED" : "FAILED")
              << "  time=" << blocked_time << "s"
              << "  speedup=" << (naive_time / blocked_time) << "x\n";

    // ── PARALLEL ──
    start_time = omp_get_wtime();
    parallel_matmul(C_parallel, A, B, m, n, p);
    double parallel_time = omp_get_wtime() - start_time;

    write_matrix(result_file, C_parallel, m, p);
    bool parallel_correct = validate_result(result_file, reference_file);
    std::cout << "Parallel : " << (parallel_correct ? "PASSED" : "FAILED")
              << "  time=" << parallel_time << "s"
              << "  speedup=" << (naive_time / parallel_time) << "x\n";

    // ── SUMMARY ──
    std::cout << "\nCase " << case_number
              << " (" << m << "x" << n << "x" << p << "):\n";
    std::cout << "  Naive    time : " << naive_time    << " s\n";
    std::cout << "  Blocked  time : " << blocked_time  << " s"
              << "  (speedup: " << (naive_time / blocked_time)  << "x)\n";
    std::cout << "  Parallel time : " << parallel_time << " s"
              << "  (speedup: " << (naive_time / parallel_time) << "x)\n";

    delete[] A;
    delete[] B;
    delete[] C_naive;
    delete[] C_blocked;
    delete[] C_parallel;

    return 0;
}