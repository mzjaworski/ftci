#ifndef INSTRUCTIONS_HPP
#define INSTRUCTIONS_HPP

#include <stdexcept>
#include <vector>
#include <cstdint>
#include <functional>
#include <torch/torch.h>

// Abstract base class for all instructions
class Instruction {
    public:
        virtual ~Instruction() = default;
        virtual void execute(std::vector<torch::Tensor>& registers, size_t& pc, const std::vector<uint8_t>& bytecode) const = 0;
};

class MOV : public Instruction {
    public:
        void execute(std::vector<torch::Tensor>& registers, size_t& pc, const std::vector<uint8_t>& bytecode) const override {
            uint8_t reg = bytecode[pc++];    // Register index
            int value = bytecode[pc++];      // Immediate value (constant)
            registers[reg] = torch::tensor(value);         // Move the immediate value to the register
        }
};

class ADD : public Instruction {
    public:
        void execute(std::vector<torch::Tensor>& registers, size_t& pc, const std::vector<uint8_t>& bytecode) const override {
            uint8_t regA = bytecode[pc++];   // Destination register
            uint8_t regB = bytecode[pc++];   // First source register
            uint8_t regC = bytecode[pc++];   // Second source register
            registers[regA] = registers[regB] + registers[regC];
        }
};

class SUB : public Instruction {
    public:
        void execute(std::vector<torch::Tensor>& registers, size_t& pc, const std::vector<uint8_t>& bytecode) const override {
            uint8_t regA = bytecode[pc++];   // Destination register
            uint8_t regB = bytecode[pc++];   // First source register
            uint8_t regC = bytecode[pc++];   // Second source register
            registers[regA] = registers[regB] - registers[regC];
        }
};

class MUL : public Instruction {
    public:
        void execute(std::vector<torch::Tensor>& registers, size_t& pc, const std::vector<uint8_t>& bytecode) const override {
            uint8_t regA = bytecode[pc++];   // Destination register
            uint8_t regB = bytecode[pc++];   // First source register
            uint8_t regC = bytecode[pc++];   // Second source register
            registers[regA] = registers[regB] * registers[regC];
        }
};

class NOOP : public Instruction {
    public:
        void execute(std::vector<torch::Tensor>& registers, size_t& pc, const std::vector<uint8_t>& bytecode) const override {}
};

#endif //INSTRUCTIONS_HPP
