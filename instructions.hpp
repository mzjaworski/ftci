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
        virtual void execute(general_purpose_registers& gpr, input_output_registers& ior, size_t& pc, const std::vector<float>& opcodes) const = 0;
};

class MOV : public Instruction {
    public:
        void execute(general_purpose_registers& gpr, input_output_registers& ior, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto reg = opcodes[pc++];                 // Register index
            const auto value = opcodes[pc++];               // Immediate value (constant)
            gpr[reg] = torch::ones_like(gpr[reg]) * value;    // Move the immediate value to the register
        }
};

class ADD : public Instruction {
    public:
        void execute(general_purpose_registers& gpr, input_output_registers& ior, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[pc++];   // Destination register
            const auto regB = opcodes[pc++];   // First source register
            const auto regC = opcodes[pc++];   // Second source register
            gpr[regA] = gpr[regB] + gpr[regC];
        }
};

class SUB : public Instruction {
    public:
        void execute(general_purpose_registers& gpr, input_output_registers& ior, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[pc++];   // Destination register
            const auto regB = opcodes[pc++];   // First source register
            const auto regC = opcodes[pc++];   // Second source register
            gpr[regA] = gpr[regB] - gpr[regC];
        }
};

class MUL : public Instruction {
    public:
        void execute(general_purpose_registers& gpr, input_output_registers& ior, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[pc++];   // Destination register
            const auto regB = opcodes[pc++];   // First source register
            const auto regC = opcodes[pc++];   // Second source register
            gpr[regA] = gpr[regB] * gpr[regC];
        }
};

class NOOP : public Instruction {
    public:
        void execute(general_purpose_registers& gpr, input_output_registers& ior, size_t& pc, const std::vector<float>& opcodes) const override {}
};

#endif //INSTRUCTIONS_HPP
