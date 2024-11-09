#include "../include/ftci/ftci.hpp"
#include <torch/torch.h>
#include <iostream>

void print_state(const std::shared_ptr<mz::ftci::interpreter::program_state>& ps) {
    std::cout << "PC = " << ps->pc << std::endl;
    std::cout << "IC = " << ps->ic << std::endl;
    std::cout << ps->_ir.dump() << std::endl;
    std::cout << ps->_gpr.dump() << std::endl;
    std::cout << ps->_or.dump() << std::endl;
}

void test_1d() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>());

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
    torch::Tensor input = torch::arange(1, 11).to(torch::kFloat64);
    auto state = ctx.interpret(opcodes, input);

    std::cout << "1D CASE" << std::endl;
    print_state(state);
}

void test_2d() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>());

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
    torch::Tensor input = torch::empty({3, 10}).to(torch::kFloat64);
    input[0] = torch::full({10}, 5);
    input[1] = torch::arange(1, 11);
    input[2] = torch::arange(10, 0, -1);
    auto state = ctx.interpret(opcodes, input);

    std::cout << "2D CASE" << std::endl;
    print_state(state);
}

void test_3d() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>());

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
    torch::Tensor input = torch::empty({2, 3, 10}).to(torch::kFloat64);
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

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())      // 0
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())    // 1
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())   // 2
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())    // 3
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())   // 4
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())      // 5
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())      // 6
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())      // 7
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>())     // 8
        .add_instruction(std::make_shared<mz::ftci::instruction::JNE>())      // 9
        .add_instruction(std::make_shared<mz::ftci::instruction::JE>())       // 10
        .add_instruction(std::make_shared<mz::ftci::instruction::AGE>())      // 11
        .add_instruction(std::make_shared<mz::ftci::instruction::SGE>());     // 12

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
        10, 7, 0, 0,        // CF = 1 -> PC = PC + 7
        4, 2, 50, 0,        // MOVCNS GP[2] = 50
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11).to(torch::kFloat64);
    auto state = ctx.interpret(opcodes, input);

    std::cout << "JUMP TEST" << std::endl;
    print_state(state);
}

void test_2d_cuda() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>());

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
    torch::Tensor input = torch::empty({3, 10}).to(torch::kFloat64).to(torch::device(torch::kCUDA));
    input[0] = torch::full({10}, 5);
    input[1] = torch::arange(1, 11);
    input[2] = torch::arange(10, 0, -1);
    auto state = ctx.interpret(opcodes, input);

    std::cout << "2D CASE CUDA" << std::endl;
    print_state(state);
}

void test_jumps_cuda() {
    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())      // 0
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())    // 1
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())   // 2
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())    // 3
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())   // 4
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())      // 5
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())      // 6
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())      // 7
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>())     // 8
        .add_instruction(std::make_shared<mz::ftci::instruction::JNE>())      // 9
        .add_instruction(std::make_shared<mz::ftci::instruction::JE>())       // 10
        .add_instruction(std::make_shared<mz::ftci::instruction::AGE>())      // 11
        .add_instruction(std::make_shared<mz::ftci::instruction::SGE>());     // 12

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
        10, 7, 0, 0,        // CF = 1 -> PC = PC + 7
        4, 2, 50, 0,        // MOVCNS GP[2] = 50
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11).to(torch::kFloat64).to(torch::device(torch::kCUDA));
    auto state = ctx.interpret(opcodes, input);

    std::cout << "JUMP TEST CUDA" << std::endl;
    print_state(state);
}

void test_1d_rolling_window_metric() {

    // very dirty as it's just made for testing purposes
    class RMA: public mz::ftci::instruction::instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override {
            const auto destination = opcodes[0];
            const auto source = opcodes[1];
            const long int window_size = std::round(std::abs(opcodes[2]));

            torch::Tensor kernel = torch::ones({1, 1, window_size}) / static_cast<float>(window_size);

            // compute ma
            torch::Tensor data = ps->_gpr[source].get_data().view({1, 1, -1}).to(torch::kFloat);
            data = torch::nn::functional::conv1d(data, kernel).view({-1});

            // overwrite correct part of the register memory, shapes still have to match!
            ps->_gpr[destination].set_data(data, ps->_gpr[destination].get_range()); // update_index_range is called first so we can use this information here to update correct indices
        }

        virtual void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
            const auto destination = opcodes[0];
            const auto source = opcodes[1];
            const long int window_size = std::round(std::abs(opcodes[2]));
            ps->_gpr[destination].set_range(ps->_gpr[source].get_range() + mz::ftci::storage::index_range({window_size - 1}, {0}));
        }
    };

    mz::ftci::interpreter::context ctx(1, 1, 8);

    ctx.add_instruction(std::make_shared<mz::ftci::instruction::NOOP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVIN>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVOUT>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVGP>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MOVCNS>())
        .add_instruction(std::make_shared<mz::ftci::instruction::ADD>())
        .add_instruction(std::make_shared<mz::ftci::instruction::SUB>())
        .add_instruction(std::make_shared<mz::ftci::instruction::MUL>())
        .add_instruction(std::make_shared<mz::ftci::instruction::HALT>())
        .add_instruction(std::make_shared<RMA>());

    // instructions
    std::vector<float> opcodes = {
        0, 0, 0, 0,         // NOOP
        0, 0, 0, 0,         // NOOP
        1, 0, 0, 0,         // MOVIN GP[0] = IR[0; :]
        1, 1, 0, 0,         // MOVIN GP[1] = IR[0; :]
        1, 2, 10, 0,        // MOVIN GP[2] = IR[0; :]
        3, 5, 0, 0,         // MOVGP GP[5] = GP[0]
        4, 6, 3.233, 0,     // MOVCNS GP[6] = 3.233
        4, 0, 0, 0,         // MOVCNS GP[7] = 0
        7, 3, 1, 2,         // MUL GP[3] = GP[1] * GP[2]
        9, 3, 3, 3,         // RMA GP[3] = RMA[3](GP[3])
        5, 3, 3, 0,         // ADD GP[3] = GP[3] + GP[0]
        6, 3, 3, 6,         // SUB GP[3] = GP[3] - GP[6]
        5, 7, 3, 7,         // ADD GP[7] = GP[3] + GP[7]
        2, 0, 3, 0,         // MOVOUT OR[0] = GP[3]
        8, 0, 0, 0          // HALT
    };

    // example input data
    torch::Tensor input = torch::arange(1, 11).to(torch::kFloat64);
    auto state = ctx.interpret(opcodes, input);

    std::cout << "1D CASE" << std::endl;
    print_state(state);
}

int main() {
    test_1d();
    test_2d();
    test_3d();
    test_jumps();
    test_2d_cuda();
    test_jumps_cuda();
    test_1d_rolling_window_metric();
    return 0;
}