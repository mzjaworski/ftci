#include "context.hpp"
#include <iostream>
#include <torch/torch.h>

void test_1d() {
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
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; :]
        1, 1, 0, 0,         // MOVIN GP[1] = IR[0; :]
        1, 2, 10, 0,        // MOVIN GP[2] = IR[0; :]
        3, 5, 0, 0,         // MOVGP GP[5] = GP[0]
        4, 6, 3.233, 0,     // MOVCNS GP[6] = 3.233
        7, 3, 1, 2,         // MUL GP[3] = GP[1] * GP[2]
        5, 3, 3, 0,         // ADD GP[3] = GP[3] + GP[0]
        6, 3, 3, 6,         // SUB GP[3] = GP[3] - GP[6]
        2, 0, 3, 0,         // MOVOUT OR[0] = GP[3]
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11);

    std::cout << "1D CASE" << std::endl;
    ctx.interpret(opcodes, input);
}

void test_2d() {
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
        0, 0, 2, 0,         // NOOP
        8, 0                // MALFORMED HALT -> SHOULD BE ABORTED AND IC = 12
    };

    // example input data
    torch::Tensor input = torch::empty({3, 10});
    input[0] = torch::full({10}, 5);
    input[1] = torch::arange(1, 11);
    input[2] = torch::arange(10, 0, -1);

    std::cout << "2D CASE" << std::endl;
    ctx.interpret(opcodes, input);
}

void test_3d() {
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
        3, 5, 0, 0,         // MOVGP GP[5] = GP[0]
        4, 6, 3.233, 0,     // MOVCNS GP[6] = 3.233
        7, 3, 1, 2,         // MUL GP[3] = GP[1] * GP[2]
        5, 3, 3, 0,         // ADD GP[3] = GP[3] + GP[0]
        6, 3, 3, 6,         // SUB GP[3] = GP[3] - GP[6]
        2, 0, 3, 0,         // MOVOUT OR[0] = GP[3]
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::empty({2, 3, 10});
    input[0][0] = torch::full({10}, 5);
    input[0][1] = torch::arange(1, 11);
    input[0][2] = torch::arange(10, 0, -1);

    input[1][0] = torch::full({10}, 10);
    input[1][1] = torch::arange(11, 21);
    input[1][2] = torch::arange(20, 10, -1);

    std::cout << "3D CASE" << std::endl;
    ctx.interpret(opcodes, input);
}

void test_jumps() {
    context ctx(1, 1, 8);

    ctx.add_instruction(std::make_unique<NOOP>())          // 0
        .add_instruction(std::make_unique<MOVIN>())        // 1
        .add_instruction(std::make_unique<MOVOUT>())       // 2
        .add_instruction(std::make_unique<MOVGP>())        // 3
        .add_instruction(std::make_unique<MOVCNS>())       // 4
        .add_instruction(std::make_unique<ADD>())          // 5
        .add_instruction(std::make_unique<SUB>())          // 6
        .add_instruction(std::make_unique<MUL>())          // 7
        .add_instruction(std::make_unique<HALT>())         // 8
        .add_instruction(std::make_unique<JNE>())          // 9
        .add_instruction(std::make_unique<JE>())           // 10
        .add_instruction(std::make_unique<AGE>())          // 11
        .add_instruction(std::make_unique<SGE>());         // 12

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0, 0,         // NOOP
        0, 0, 0, 0,         // NOOP
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; :]
        4, 1, 5, 0,         // MOVCNS GP[1] = 5
        4, 2, 15, 0,        // MOVCNS GP[2] = 15
        11, 0, 1, 0,        // GP[0] >= GP[1] -> CF = 1
        10, 6, 0, 0,        // CF = 1 -> PC = PC + 6
        11, 2, 0, 0,        // GP[2] >= GP[0] -> CF = 1
        10, 6, 0, 0,        // CF = 1 -> PC = PC + 6
        4, 2, 50, 0,        // MOVCNS GP[2] = 50
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11);

    std::cout << "JUMP TEST" << std::endl;
    ctx.interpret(opcodes, input);
}

void test_2d_cuda() {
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
        0, 0, 2, 0,         // NOOP
        8, 0                // MALFORMED HALT -> SHOULD BE ABORTED AND IC = 12
    };

    // example input data
    torch::Tensor input = torch::empty({3, 10}).to(torch::device(torch::kCUDA));
    input[0] = torch::full({10}, 5);
    input[1] = torch::arange(1, 11);
    input[2] = torch::arange(10, 0, -1);

    std::cout << "2D CASE" << std::endl;
    ctx.interpret(opcodes, input);
}

void test_jumps_cuda() {
    context ctx(1, 1, 8);

    ctx.add_instruction(std::make_unique<NOOP>())          // 0
        .add_instruction(std::make_unique<MOVIN>())        // 1
        .add_instruction(std::make_unique<MOVOUT>())       // 2
        .add_instruction(std::make_unique<MOVGP>())        // 3
        .add_instruction(std::make_unique<MOVCNS>())       // 4
        .add_instruction(std::make_unique<ADD>())          // 5
        .add_instruction(std::make_unique<SUB>())          // 6
        .add_instruction(std::make_unique<MUL>())          // 7
        .add_instruction(std::make_unique<HALT>())         // 8
        .add_instruction(std::make_unique<JNE>())          // 9
        .add_instruction(std::make_unique<JE>())           // 10
        .add_instruction(std::make_unique<AGE>())          // 11
        .add_instruction(std::make_unique<SGE>());         // 12

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0, 0,         // NOOP
        0, 0, 0, 0,         // NOOP
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; :]
        4, 1, 5, 0,         // MOVCNS GP[1] = 5
        4, 2, 15, 0,        // MOVCNS GP[2] = 15
        11, 0, 1, 0,        // GP[0] >= GP[1] -> CF = 1
        10, 6, 0, 0,        // CF = 1 -> PC = PC + 6
        11, 2, 0, 0,        // GP[2] >= GP[0] -> CF = 1
        10, 6, 0, 0,        // CF = 1 -> PC = PC + 6
        4, 2, 50, 0,        // MOVCNS GP[2] = 50
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11).to(torch::device(torch::kCUDA));

    std::cout << "JUMP TEST" << std::endl;
    ctx.interpret(opcodes, input);
}

int main() {
    test_1d();
    test_2d();
    test_3d();
    test_jumps();
    test_2d_cuda();
    test_jumps_cuda();
    return 0;
}