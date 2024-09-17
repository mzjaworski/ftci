#ifndef VIRTUAL_MACHINE_HPP
#define VIRTUAL_MACHINE_HPP

#include "instructions.hpp"

#include <iostream>
#include <vector>
#include <memory>
#include <stdexcept>
#include <functional>
#include <torch/torch.h>

class virtual_machine {
    public:
        virtual_machine(const int32_t register_count): register_count(register_count) {}

        virtual_machine& add_instruction(std::unique_ptr<Instruction>&& instruction) {
            instructions.push_back(std::move(instruction));
            return *this;
        }

        // Execute the bytecode
        void execute(const std::vector<uint8_t>& bytecode) {

            // initialize registers
            std::vector<torch::Tensor> registers;
            registers.resize(register_count);

            for (int index = 0; index < register_count; index++) {
                registers[index] = torch::zeros({1});
            }

            // initialize program counter
            size_t pc = 0;

            while (pc < bytecode.size()) {
                uint8_t opcode = bytecode[pc++];
                instructions[opcode]->execute(registers, pc, bytecode);  // No constant pool needed
            }

            // Print the contents of all registers
            for (size_t i = 0; i < registers.size(); ++i) {
                std::cout << "R" << i << " = " << registers[i] << std::endl;
            }

        }

    private:
        int32_t register_count;
        std::vector<std::unique_ptr<Instruction>> instructions;  // Instruction set

};

#endif //VIRTUAL_MACHINE_HPP
