#ifndef INSTRUCTIONS_HPP
#define INSTRUCTIONS_HPP

#include "registers.hpp"

#include <stdexcept>
#include <vector>
#include <cstdint>
#include <functional>
#include <torch/torch.h>

// Abstract base class for all instructions
class Instruction {
    public:
        virtual ~Instruction() = default;
        virtual void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const = 0;
};

class MOV : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto reg = opcodes[pc++];                   // Register index
            const auto value = opcodes[pc++];                 // Immediate value (constant)
            _gpr[reg] = torch::ones_like(_gpr[reg]) * value;    // Move the immediate value to the register
        }
};

class ADD : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[pc++];   // Destination register
            const auto regB = opcodes[pc++];   // First source register
            const auto regC = opcodes[pc++];   // Second source register
            _gpr[regA] = _gpr[regB] + _gpr[regC];
        }
};

class SUB : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[pc++];   // Destination register
            const auto regB = opcodes[pc++];   // First source register
            const auto regC = opcodes[pc++];   // Second source register
            _gpr[regA] = _gpr[regB] - _gpr[regC];
        }
};

class MUL : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[pc++];   // Destination register
            const auto regB = opcodes[pc++];   // First source register
            const auto regC = opcodes[pc++];   // Second source register
            _gpr[regA] = _gpr[regB] * _gpr[regC];
        }
};

class NOOP : public Instruction {
    public:
        void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, size_t&, const std::vector<float>&) const override {}
};

#endif //INSTRUCTIONS_HPP
