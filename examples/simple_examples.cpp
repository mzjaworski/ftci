#include "../include/ftci/ftci.hpp"
#include <torch/torch.h>
#include <iostream>

void print_state(const std::shared_ptr<mz::ftci::interpreter::program_state>& ps) {
    std::cout << "PC = " << ps->pc << std::endl;
    std::cout << "IC = " << ps->ic << std::endl;
    ps->_ir.dump();
    ps->_gpr.dump();
    ps->_or.dump();
}

void test_1d() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::HALT>());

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
    auto state = ctx.interpret(opcodes, input);

    std::cout << "1D CASE" << std::endl;
    print_state(state);
}

void test_2d() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::HALT>());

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
    auto state = ctx.interpret(opcodes, input);

    std::cout << "2D CASE" << std::endl;
    print_state(state);
}

void test_3d() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::HALT>());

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
    auto state = ctx.interpret(opcodes, input);

    std::cout << "3D CASE" << std::endl;
    print_state(state);
}

void test_jumps() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::NOOP>())      // 0
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVIN>())           // 1
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVOUT>())          // 2
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVGP>())           // 3
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVCNS>())          // 4
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::ADD>())         // 5
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::SUB>())         // 6
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::MUL>())         // 7
        .add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::HALT>())     // 8
        .add_instruction(std::make_shared<mz::ftci::instruction::branching::JNE>())          // 9
        .add_instruction(std::make_shared<mz::ftci::instruction::branching::JE>())           // 10
        .add_instruction(std::make_shared<mz::ftci::instruction::conditional::AGE>())        // 11
        .add_instruction(std::make_shared<mz::ftci::instruction::conditional::SGE>());       // 12

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0, 0,         // NOOP
        0, 0, 0, 0,         // NOOP
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; :]
        4, 1, 5, 0,         // MOVCNS GP[1] = 5
        4, 2, 15, 0,        // MOVCNS GP[2] = 15
        11, 0, 1, 0,        // GP[0] >= GP[1] -> CF = 1
        10, 18, 0, 0,       // CF = 1 -> PC = PC + 18
        11, 2, 0, 0,        // GP[2] >= GP[0] -> CF = 1
        10, 6, 0, 0,        // CF = 1 -> PC = PC + 6
        4, 2, 50, 0,        // MOVCNS GP[2] = 50
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11);
    auto state = ctx.interpret(opcodes, input);

    std::cout << "JUMP TEST" << std::endl;
    print_state(state);
}

void test_2d_cuda() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::HALT>());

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
    auto state = ctx.interpret(opcodes, input);

    std::cout << "2D CASE CUDA" << std::endl;
    print_state(state);
}

void test_jumps_cuda() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::NOOP>())      // 0
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVIN>())           // 1
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVOUT>())          // 2
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVGP>())           // 3
        .add_instruction(std::make_shared<mz::ftci::instruction::memory::MOVCNS>())          // 4
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::ADD>())         // 5
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::SUB>())         // 6
        .add_instruction(std::make_shared<mz::ftci::instruction::arithmetic::MUL>())         // 7
        .add_instruction(std::make_shared<mz::ftci::instruction::miscellaneous::HALT>())     // 8
        .add_instruction(std::make_shared<mz::ftci::instruction::branching::JNE>())          // 9
        .add_instruction(std::make_shared<mz::ftci::instruction::branching::JE>())           // 10
        .add_instruction(std::make_shared<mz::ftci::instruction::conditional::AGE>())        // 11
        .add_instruction(std::make_shared<mz::ftci::instruction::conditional::SGE>());       // 12

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0, 0,         // NOOP
        0, 0, 0, 0,         // NOOP
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; :]
        4, 1, 5, 0,         // MOVCNS GP[1] = 5
        4, 2, 15, 0,        // MOVCNS GP[2] = 15
        11, 0, 1, 0,        // GP[0] >= GP[1] -> CF = 1
        10, 18, 0, 0,       // CF = 1 -> PC = PC + 18
        11, 2, 0, 0,        // GP[2] >= GP[0] -> CF = 1
        10, 6, 0, 0,        // CF = 1 -> PC = PC + 6
        4, 2, 50, 0,        // MOVCNS GP[2] = 50
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11).to(torch::device(torch::kCUDA));
    auto state = ctx.interpret(opcodes, input);

    std::cout << "JUMP TEST CUDA" << std::endl;
    print_state(state);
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