#ifndef VIRTUAL_MACHINE_HPP
#define VIRTUAL_MACHINE_HPP

#include "instructions.hpp"

#include <iostream>
#include <vector>
#include <memory>
#include <stdexcept>
#include <functional>
#include <torch/torch.h>
#include <cmath>


class instruction_set {
    public:
        instruction_set() = default;

        void add_instruction(std::unique_ptr<Instruction>&& instruction) {
            instructions.push_back(std::move(instruction));
        }

        std::unique_ptr<Instruction>& operator[](const size_t index) {
            const size_t casted_index = index % instructions.size();
            return instructions[casted_index];
        }

        std::unique_ptr<Instruction>& operator[](const std::floating_point auto index) {
            const size_t casted_index = std::round(std::abs(index));
            return (*this)[casted_index];
        }

    private:
        std::vector<std::unique_ptr<Instruction>> instructions;
};

class context {
    public:
        context(const int32_t ir_count, const int32_t or_count, const int32_t gpr_count): ir_count(ir_count), or_count(or_count), gpr_count(gpr_count) {}

        context& add_instruction(std::unique_ptr<Instruction>&& instruction) {
            is.add_instruction(std::move(instruction));
            return *this;
        }

        // Execute the bytecode
        void interpret(const std::vector<float>& opcodes, const torch::Tensor data) {

            // verify input size
            if (data.sizes().size() != 2)
                throw std::invalid_argument("data must be a 2-dimensional tensor");

            //

            // initialize registers
            input_registers _ir(ir_count, data);
            output_registers _or(or_count, data);
            general_purpose_registers _gpr(gpr_count, data);

            // initialize program counter
            size_t pc = 0;

            try {
                while (pc < opcodes.size()) {
                    const auto opcode = opcodes[pc++];
                    is[opcode]->safe_execute(_ir, _or, _gpr, pc, opcodes);  // No constant pool needed
                }
            } catch (const program_halted& e) {}

            _ir.dump();
            _gpr.dump();
            _or.dump();

        }

    private:
        instruction_set is;
        int32_t ir_count;
        int32_t or_count;
        int32_t gpr_count;

};

#endif //VIRTUAL_MACHINE_HPP
