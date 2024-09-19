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
#include <algorithm>

class instruction_set {
    public:
        instruction_set() = default;

        void add_instruction(std::unique_ptr<Instruction>&& instruction) {
            instructions.push_back(std::move(instruction));
        }

        const std::vector<std::unique_ptr<Instruction>>& supported_instructions() {
            return instructions;
        }

        const std::unique_ptr<Instruction>& operator[](const size_t index) {
            const size_t casted_index = index % instructions.size();
            return instructions[casted_index];
        }

        const std::unique_ptr<Instruction>& operator[](const std::floating_point auto index) {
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
        void interpret(const std::vector<float>& opcodes, const torch::Tensor& data) {

            // verify input size
            if (data.sizes().size() != 2)
                throw std::invalid_argument("data must be a 2-dimensional tensor");

            // find instruction consuming the most opcodes
            const auto& instructions = is.supported_instructions();
            const auto widest_instruction_iterator = std::ranges::max_element(instructions,
                [](const auto& lhs, const auto& rhs) -> bool { return lhs->opcode_cost() < rhs->opcode_cost(); });
            const size_t widest_instruction = (*widest_instruction_iterator)->opcode_cost();

            // initialize registers
            input_registers _ir(ir_count, data);
            output_registers _or(or_count, data);
            general_purpose_registers _gpr(gpr_count, data);

            // initialize program and instruction counters
            counter pc = 0;
            counter ic = 0;

            try {
                while (pc < opcodes.size()) {
                    // get next instructions opcode
                    const auto opcode = opcodes[pc++];

                    // compute maximum expected program counter
                    const size_t expected_program_counter = pc + widest_instruction;

                    // execute instruction
                    is[opcode]->safe_execute(_ir, _or, _gpr, pc, ic, opcodes);  // No constant pool needed

                    // as expected_program_counter >= pc we can just increment pc to their difference
                    pc += expected_program_counter - pc;
                }
            } catch (const program_halted&) {}

            std::cout << "PC = " << pc << std::endl;
            std::cout << "IC = " << ic << std::endl;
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
