#ifndef INSTRUCTIONS_HPP
#define INSTRUCTIONS_HPP

#include <stdexcept>
#include <vector>
#include <cstdint>
#include <functional>


// Abstract base class for all instructions
class Instruction {
    public:
        virtual ~Instruction() = default;
        virtual void execute(std::vector<int>& registers, size_t& pc, const std::vector<uint8_t>& bytecode, const std::vector<int>& constants) const = 0;
};

class MovInstruction : public Instruction {
    public:
        void execute(std::vector<int>& registers, size_t& pc, const std::vector<uint8_t>& bytecode, const std::vector<int>&) const override {
            uint8_t reg = bytecode[pc++];    // Register index
            int value = bytecode[pc++];      // Immediate value (constant)
            registers[reg] = value;          // Move the immediate value to the register
        }
};

class LoadInstruction : public Instruction {
    public:
        void execute(std::vector<int>& registers, size_t& pc, const std::vector<uint8_t>& bytecode, const std::vector<int>& constants) const override {
            uint8_t reg = bytecode[pc++];    // Register index
            int value = bytecode[pc++];      // Value to load
            registers[reg] = value;
        }
};

class AddInstruction : public Instruction {
    public:
        void execute(std::vector<int>& registers, size_t& pc, const std::vector<uint8_t>& bytecode, const std::vector<int>& constants) const override {
            uint8_t regA = bytecode[pc++];   // Destination register
            uint8_t regB = bytecode[pc++];   // First source register
            uint8_t regC = bytecode[pc++];   // Second source register
            registers[regA] = registers[regB] + registers[regC];
        }
};

class SubInstruction : public Instruction {
    public:
        void execute(std::vector<int>& registers, size_t& pc, const std::vector<uint8_t>& bytecode, const std::vector<int>& constants) const override {
            uint8_t regA = bytecode[pc++];   // Destination register
            uint8_t regB = bytecode[pc++];   // First source register
            uint8_t regC = bytecode[pc++];   // Second source register
            registers[regA] = registers[regB] - registers[regC];
        }
};

class MulInstruction : public Instruction {
    public:
        void execute(std::vector<int>& registers, size_t& pc, const std::vector<uint8_t>& bytecode, const std::vector<int>& constants) const override {
            uint8_t regA = bytecode[pc++];   // Destination register
            uint8_t regB = bytecode[pc++];   // First source register
            uint8_t regC = bytecode[pc++];   // Second source register
            registers[regA] = registers[regB] * registers[regC];
        }
};

class HaltInstruction : public Instruction {
    public:
        void execute(std::vector<int>&, size_t&, const std::vector<uint8_t>&, const std::vector<int>&) const override {
            throw std::runtime_error("HALT instruction encountered");
        }
};

#endif //INSTRUCTIONS_HPP
