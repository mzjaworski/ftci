#include "context.hpp"
#include <iostream>
#include <torch/torch.h>

int main() {
    context ctx(1, 16);

    ctx.add_instruction(std::make_unique<NOOP>())
        .add_instruction(std::make_unique<MOV>())
        .add_instruction(std::make_unique<ADD>())
        .add_instruction(std::make_unique<SUB>())
        .add_instruction(std::make_unique<MUL>());

    std::vector<float> bytecode = {
        5, 0, 10,         // NOOP, NOOP, NOOP
        6, 0, 10,        // MOV R0, 10
        1, 1, 20,        // MOV R1, 20
        2, 2, 0, 1,      // ADD R2, R0, R1 (R2 = R0 + R1)
        1, 3, 2,         // MOV R3, 2
        4, 0, 2, 3,      // MUL R0, R2, R3 (R0 = R2 * R3)
    };

    ctx.interpret(bytecode);

    return 0;
}