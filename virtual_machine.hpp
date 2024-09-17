#ifndef VIRTUAL_MACHINE_HPP
#define VIRTUAL_MACHINE_HPP

#include "instructions.hpp"

#include <iostream>
#include <vector>
#include <memory>
#include <stdexcept>
#include <functional>


class virtual_machine {
    public:
        virtual_machine() {
            registers.resize(4);  // 4 registers (R0, R1, R2, R3)
            initInstructions();   // Initialize the instruction set
        }

        // Execute the bytecode
        void execute(const std::vector<uint8_t>& bytecode) {
            size_t pc = 0;  // Program counter

            try {
                while (pc < bytecode.size()) {
                    uint8_t opcode = bytecode[pc++];
                    instructions[opcode]->execute(registers, pc, bytecode, {});  // No constant pool needed
                }
            } catch (const std::runtime_error& e) {
                std::cout << "VM halted: " << e.what() << std::endl;
            }
        }

        // Print the contents of all registers
        void printRegisters() const {
            for (size_t i = 0; i < registers.size(); ++i) {
                std::cout << "R" << i << " = " << registers[i] << std::endl;
            }
        }

    private:
        std::vector<int> registers;  // Registers (4 in this case)
        std::vector<std::unique_ptr<Instruction>> instructions;  // Instruction set

        // Initialize the instruction set
        void initInstructions() {
            instructions.resize(256);  // Maximum of 256 opcodes
            instructions[1] = std::make_unique<MovInstruction>();    // MOV opcode = 1
            instructions[2] = std::make_unique<AddInstruction>();    // ADD opcode = 2
            instructions[3] = std::make_unique<SubInstruction>();    // SUB opcode = 3
            instructions[4] = std::make_unique<MulInstruction>();    // MUL opcode = 4
            instructions[5] = std::make_unique<HaltInstruction>();   // HALT opcode = 5
        }
};

#endif //VIRTUAL_MACHINE_HPP
