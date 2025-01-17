#include <cuda_runtime.h>
#include <iostream>
#include <cmath>

// Kernel to compute softmax for each row of the tensor
__global__ void softmax_kernel(const float* input, float* output, int rows, int cols) {
    // Determine the row to process
    int row = blockIdx.x;
    if (row >= rows) return;

    // Shared memory for the current row
    extern __shared__ float shared[];

    // Calculate the index for the current thread
    int tid = threadIdx.x;
    
    // Load the row into shared memory
    if (tid < cols) {
        shared[tid] = input[row * cols + tid];
    }
    __syncthreads();

    // Step 1: Compute max for numerical stability
    float max_val = -INFINITY;
    if (tid < cols) {
        max_val = shared[0];
        for (int i = 1; i < cols; i++) {
            max_val = fmaxf(max_val, shared[i]);
        }
    }
    __syncthreads();

    // Step 2: Compute exponentials and their sum
    float sum = 0.0f;
    if (tid < cols) {
        shared[tid] = expf(shared[tid] - max_val);
        sum += shared[tid];
    }
    __syncthreads();

    // Step 3: Compute the softmax result
    if (tid < cols) {
        output[row * cols + tid] = shared[tid] / sum;
    }
}

// Host function to launch the kernel
void softmax(const float* input, float* output, int rows, int cols) {
    // Allocate device memory
    float *d_input, *d_output;
    size_t size = rows * cols * sizeof(float);
    cudaMalloc(&d_input, size);
    cudaMalloc(&d_output, size);

    // Copy input to device
    cudaMemcpy(d_input, input, size, cudaMemcpyHostToDevice);

    // Launch the kernel
    int threadsPerBlock = cols;
    size_t sharedMemorySize = cols * sizeof(float);
    softmax_kernel<<<rows, threadsPerBlock, sharedMemorySize>>>(d_input, d_output, rows, cols);

    // Copy the output back to the host
    cudaMemcpy(output, d_output, size, cudaMemcpyDeviceToHost);

    // Free device memory
    cudaFree(d_input);
    cudaFree(d_output);
}

// Main function for testing
int main() {
    const int rows = 2048;
    const int cols = 128;
    float input[rows][cols];
    float output[rows][cols];

    // fill the input tensor with random values
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            input[i][j] = (float)rand() / RAND_MAX;
        }
    }

    // // Print the input tensor
    // for (int i = 0; i < rows; i++) {
    //     for (int j = 0; j < cols; j++) {
    //         std::cout << input[i][j] << " ";
    //     }
    //     std::cout << std::endl;
    // }

    // Run softmax
    softmax(&input[0][0], &output[0][0], rows, cols);

    // // Print the results
    // for (int i = 0; i < rows; i++) {
    //     for (int j = 0; j < cols; j++) {
    //         std::cout << output[i][j] << " ";
    //     }
    //     std::cout << std::endl;
    // }

    return 0;
}
