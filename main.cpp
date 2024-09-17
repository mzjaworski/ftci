#include "virtual_machine.hpp"
#include <iostream>
#include <torch/torch.h>

int main() {
    // Print LibTorch version
    std::cout << "LibTorch Version: " << TORCH_VERSION << std::endl;

    // Create a tensor (3x3) filled with random values
    torch::Tensor tensor = torch::rand({3, 3});
    std::cout << "Random Tensor (2x3):\n" << tensor << std::endl;

    // Create a tensor of zeros (3x3)
    torch::Tensor zeros = torch::zeros({3, 3});
    std::cout << "Zeros Tensor (3x3):\n" << zeros << std::endl;

    // Add two tensors
    torch::Tensor sum = tensor + zeros;
    std::cout << "Sum of Tensor and Zeros:\n" << sum << std::endl;

    // Perform matrix multiplication
    torch::Tensor mat1 = torch::rand({2, 3});
    torch::Tensor mat2 = torch::rand({3, 2});
    torch::Tensor result = torch::matmul(mat1, mat2);
    std::cout << "Matrix Multiplication (2x3) * (3x2):\n" << result << std::endl;

    // Perform element-wise multiplication
    torch::Tensor mul_result = tensor * tensor;
    std::cout << "Element-wise multiplication of Tensor:\n" << mul_result << std::endl;

    virtual_machine vm;
    std::vector<uint8_t> bytecode = {
        1, 0, 10,        // MOV R0, 10
        1, 1, 20,        // MOV R1, 20
        2, 2, 0, 1,      // ADD R2, R0, R1 (R2 = R0 + R1)
        1, 3, 2,         // MOV R3, 2
        4, 0, 2, 3,      // MUL R0, R2, R3 (R0 = R2 * R3)
        5                // HALT
    };

    // Run the VM
    vm.execute(bytecode);

    // Print the registers after execution
    vm.printRegisters();

    return 0;
}