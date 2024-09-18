#include "context.hpp"
#include <iostream>
#include <torch/torch.h>

int main() {
    context ctx(1, 1, 8);

    ctx.add_instruction(std::make_unique<NOOP>())
        .add_instruction(std::make_unique<MOV>())
        .add_instruction(std::make_unique<ADD>())
        .add_instruction(std::make_unique<SUB>())
        .add_instruction(std::make_unique<MUL>());

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0,         // NOOP, NOOP, NOOP
        1, 0, 10,        // MOV R0, 10
        1, 1, 20,        // MOV R1, 20
        2, 2, 0, 1,      // ADD R2, R0, R1 (R2 = R0 + R1)
        1, 3, 2,         // MOV R3, 2
        4, 0, 2, 3,      // MUL R0, R2, R3 (R0 = R2 * R3)
    };

    // example input data
    torch::Tensor input = torch::empty({3, 10});
    input[0] = torch::full({10}, 5);
    input[1] = torch::arange(1, 11);
    input[2] = torch::arange(10, 0, -1);

    ctx.interpret(opcodes, input);

    return 0;
}