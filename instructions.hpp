#ifndef INSTRUCTIONS_HPP
#define INSTRUCTIONS_HPP

#include "registers.hpp"
#include "exceptions.hpp"

#include <stdexcept>
#include <vector>
#include <cstdint>
#include <functional>
#include <torch/torch.h>

class counter {
    private:
        size_t value;

    public:
        counter(size_t value = 0) : value(value) {}

        // Disable copy and move constructors
        counter(const counter&) = delete;
        counter(counter&&) = delete;

        // Disable copy and move assignment operators
        counter& operator=(const counter&) = delete;
        counter& operator=(counter&&) = delete;

        // allow incrementing
        counter& operator++() {
            ++value;
            return *this;
        }

        counter operator++(int) {
            return value++;
        }

        counter& operator+=(const size_t increment) {
            value += increment;
            return *this;
        }

        friend counter operator+(const counter& lhs, const size_t rhs) {
            return lhs.value + rhs;
        }

        // explicitly prohibit decrementing
        counter& operator--() = delete;
        counter operator--(int) = delete;
        counter& operator-=(const size_t) = delete;
        friend counter operator-(const counter&, const size_t) = delete;

        operator size_t() const {
            return value;
        }
};

// Abstract base class for all instructions
class Instruction {
    protected:
        Instruction(const size_t opcode_budget = 3): _opcode_budget(opcode_budget) {}

    public:
        virtual ~Instruction() = default;

        /**
        * Executes instruction safely meaning ensuring that externally it consumed exactly opcode_cost() opcodes
        */
        void safe_execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, counter& pc, counter& ic, const std::vector<float>& opcodes) const {
            // increment instruction counter
            ic += 1;

            // store expected program counter before and after execution
            const size_t expected_program_counter = pc + this->opcode_cost();

            // verify that we have enough leftover opcodes to run this instruction
            if (expected_program_counter > (opcodes.size() - 1))
                throw program_halted(); // TODO do we really want to just halt?

            this->execute(_ir, _or, _gpr, pc, opcodes);
            const size_t actual_program_counter = pc;

            // if actual program counter is greater than expected program counter we are in inconsistent state
            if (actual_program_counter > expected_program_counter)
                throw inconsistent_state("Instruction consumed more opcodes than the allocated budget allows!");

            // move program counter to the correct place
            pc += expected_program_counter - actual_program_counter;
        }

        /**
        * Maximum opcode budget allocated for this instruction
        */
        size_t opcode_cost() const {
            return _opcode_budget;
        }

    protected:
        virtual void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const = 0; // instruction logic that has to be implemented
        size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

};

class MOVIN: public Instruction {
    public: // number of consumed opcodes varies for this instruction, it all depends on the input size shape
        MOVIN(const size_t opcode_cost = 3): Instruction(opcode_cost) {}

    private:
        void execute(input_registers& _ir, output_registers&, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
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

class MOVOUT: public Instruction {
    void execute(input_registers&, output_registers& _or, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto destination = opcodes[pc++];
        const auto source = opcodes[pc++];
        _or[destination] = _gpr[source];
    }
};

class MOVGP: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto destination = opcodes[pc++];
        const auto source = opcodes[pc++];
        _gpr[destination] = _gpr[source];
    }
};

class MOVCNS: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto reg = opcodes[pc++];                   // Register index
        const auto value = opcodes[pc++];                 // Immediate value (constant)
        _gpr[reg] = torch::ones_like(_gpr[reg]) * value;    // Move the immediate value to the register
    }
};

class ADD: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = _gpr[regB] + _gpr[regC];
    }
};

class SUB: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = _gpr[regB] - _gpr[regC];
    }
};

class MUL: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = _gpr[regB] * _gpr[regC];
    }
};

class NOOP: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers&, counter&, const std::vector<float>&) const override {
        /* NOOP */
    }
};

class HALT: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers&, counter&, const std::vector<float>&) const override {
        throw program_halted();
    }
};

#endif //INSTRUCTIONS_HPP
