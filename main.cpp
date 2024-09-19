#include "context.hpp"
#include <iostream>
#include <torch/torch.h>

int main() {
    context ctx(1, 1, 8);

    ctx.add_instruction(std::make_unique<NOOP>())
        .add_instruction(std::make_unique<MOVIN>())
        .add_instruction(std::make_unique<MOVOUT>())
        .add_instruction(std::make_unique<MOVGP>())
        .add_instruction(std::make_unique<MOVCNS>())
        .add_instruction(std::make_unique<ADD>())
        .add_instruction(std::make_unique<SUB>())
        .add_instruction(std::make_unique<MUL>())
        .add_instruction(std::make_unique<HALT>());

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0, 0,         // NOOP
        9, 0, 0, 0,         // NOOP
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; 0, :]
        1, 1, 0, 1,         // MOVIN GP[1] = IR[0; 1, :]
        1, 2, 0, 2,         // MOVIN GP[2] = IR[0; 2, :]
        3, 5, 0, 0,         // MOVGP GP[5] = GP[0]
        4, 6, 3.233, 0,     // MOVCNS GP[6] = 3.233
        7, 3, 1, 2,         // MUL GP[3] = GP[1] * GP[2]
        5, 3, 3, 0,         // ADD GP[3] = GP[3] + GP[0]
        6, 3, 3, 6,         // SUB GP[3] = GP[3] - GP[6]
        2, 0, 3, 0,         // MOVOUT OR[0] = GP[3]
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::empty({3, 10});
    input[0] = torch::full({10}, 5);
    input[1] = torch::arange(1, 11);
    input[2] = torch::arange(10, 0, -1);

    ctx.interpret(opcodes, input);

    return 0;
}