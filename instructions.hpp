#ifndef INSTRUCTIONS_HPP
#define INSTRUCTIONS_HPP

#include "registers.hpp"
#include "exceptions.hpp"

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

class MOVIN : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto destination = opcodes[pc++];
            const auto source = opcodes[pc++];

            // fetch input matrix mapped to the specified index
            const torch::Tensor& input_matrix = _ir[source];
            const auto input_shape = input_matrix.sizes();

            // handle various possible input shapes of the input register
            switch(input_shape.size()) {
                case 2: {
                    // compute correct input line
                    const auto size = input_shape[0];
                    const long input_line = std::round(std::abs(opcodes[pc++]));
                    _gpr[destination] = input_matrix[input_line % size];
                    break;
                }
                case 1: {
                    // just store input matrix in the register
                    _gpr[destination] = input_matrix;
                    break;
                }
                default: throw inconsistent_state("invalid shape of the IR");
            }
        }
};

class MOVOUT : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto destination = opcodes[pc++];
            const auto source = opcodes[pc++];
            _or[destination] = _gpr[source];
        }
};

class MOVGP : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            const auto destination = opcodes[pc++];
            const auto source = opcodes[pc++];
            _gpr[destination] = _gpr[source];
        }
};

class MOVCNS : public Instruction {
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

class HALT : public Instruction {
    public:
        void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, size_t& pc, const std::vector<float>& opcodes) const override {
            throw halt_called();
        }
};

#endif //INSTRUCTIONS_HPP
