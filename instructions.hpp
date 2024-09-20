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
        explicit Instruction(const size_t opcode_budget = 3): _opcode_budget(opcode_budget) {}

    public:
        virtual ~Instruction() = default;

        /**
        * Executes instruction safely meaning ensuring that externally it consumed exactly opcode_cost() opcodes
        */
        virtual void safe_execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, status_registers& sr, counter& pc, counter& ic, const std::vector<float>& opcodes) const {
            // store expected program counter after execution
            const size_t expected_program_counter = pc + this->opcode_cost();

            // verify that we have enough leftover opcodes to run this instruction
            if (expected_program_counter > opcodes.size())
                throw program_halted(); // TODO do we really want to just halt?

            // increment instruction counter and run instruction
            ic += 1; this->execute(_ir, _or, _gpr, sr, pc, opcodes);

            // store program counter after execution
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
        virtual void execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const = 0; // instruction logic that has to be implemented
        size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

};

class ControlFlowInstruction: public Instruction {
    protected:
        explicit ControlFlowInstruction(const size_t opcode_budget = 3): Instruction(opcode_budget) {}

    public:
        ~ControlFlowInstruction() override = default;

        /**
        * safe_execute override for ControlFlowInstruction derived classes, it gets rid of program counter check to allow for arbitrary program jumps
        */
        void safe_execute(input_registers& _ir, output_registers& _or, general_purpose_registers& _gpr, status_registers& sr, counter& pc, counter& ic, const std::vector<float>& opcodes) const override {
            // store expected program counter after execution
            const size_t expected_program_counter = pc + this->opcode_cost();

            // verify that we have enough leftover opcodes to run this instruction
            if (expected_program_counter > opcodes.size())
                throw program_halted(); // TODO do we really want to just halt?

            // increment instruction counter and run instruction
            ic += 1; this->execute(_ir, _or, _gpr, sr, pc, opcodes);

            // store program counter after execution
            const size_t actual_program_counter = pc;

            // check if pc points to a valid address after control flow adjustment
            if (actual_program_counter > opcodes.size())
                throw program_halted(); // TODO do we really want to just halt?

            // if no jump was performed we have to align instruction to its boundaries
            if (actual_program_counter < expected_program_counter)
                pc += expected_program_counter - actual_program_counter;
        }

};

class JNE: public ControlFlowInstruction {
    void execute(input_registers&, output_registers&, general_purpose_registers&, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const size_t offset = std::round(std::abs(opcodes[pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

        if (!sr.condition_flag) {
            pc += offset;
        }
    }
};

class JE: public ControlFlowInstruction {
    void execute(input_registers&, output_registers&, general_purpose_registers&, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const size_t offset = std::round(std::abs(opcodes[pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

        if (sr.condition_flag) {
            pc += offset;
        }
    }
};

class AGE: public Instruction { // All Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::ge(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
    }
};

class SGE: public Instruction { // Some Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::ge(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
    }
};

class ALE: public Instruction { // All Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::le(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
    }
};

class SLE: public Instruction { // Some Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::le(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
    }
};

class AGT: public Instruction { // All Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::gt(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
    }
};

class SGT: public Instruction { // Some Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::gt(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
    }
};

class ALT: public Instruction { // All Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::lt(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
    }
};

class SLT: public Instruction { // Some Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::lt(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
    }
};


class AEQ: public Instruction { // All Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::isclose(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::all(comparison).to(torch::kCPU).item<bool>();
    }
};

class SEQ: public Instruction { // Some Greater Equal
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers& sr, counter& pc, const std::vector<float>& opcodes) const override {
        const auto lhs = opcodes[pc++];
        const auto rhs = opcodes[pc++];

        const torch::Tensor comparison = torch::isclose(_gpr[lhs], _gpr[rhs]);
        sr.condition_flag = torch::any(comparison).to(torch::kCPU).item<bool>();
    }
};

class MOVIN: public Instruction {
    public: // number of consumed opcodes varies for this instruction, it all depends on the input size shape
        explicit MOVIN(const size_t opcode_cost = 3): Instruction(opcode_cost) {}

    private:
        void execute(input_registers& _ir, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
            const auto destination = opcodes[pc++];
            const auto source = opcodes[pc++];

            // fetch input matrix mapped to the specified index
            const torch::Tensor& input_matrix = _ir[source];
            const auto input_shape = input_matrix.sizes();

            // handle various possible input shapes of the input register
            switch(input_shape.size()) {
                default: {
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
            }
        }
};

class MOVOUT: public Instruction {
    void execute(input_registers&, output_registers& _or, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto destination = opcodes[pc++];
        const auto source = opcodes[pc++];
        _or[destination] = _gpr[source];
    }
};

class MOVGP: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto destination = opcodes[pc++];
        const auto source = opcodes[pc++];
        _gpr[destination] = _gpr[source];
    }
};

class MOVCNS: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto reg = opcodes[pc++];                   // Register index
        const auto value = opcodes[pc++];                 // Immediate value (constant)
        _gpr[reg] = torch::ones_like(_gpr[reg]) * value;    // Move the immediate value to the register
    }
};

class ADD: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = _gpr[regB] + _gpr[regC];
    }
};

class SUB: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = _gpr[regB] - _gpr[regC];
    }
};

class MUL: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = _gpr[regB] * _gpr[regC];
    }
};

class LXOR: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = torch::logical_xor(_gpr[regB], _gpr[regC]);
    }
};

class BXOR: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers& _gpr, status_registers&, counter& pc, const std::vector<float>& opcodes) const override {
        const auto regA = opcodes[pc++];   // Destination register
        const auto regB = opcodes[pc++];   // First source register
        const auto regC = opcodes[pc++];   // Second source register
        _gpr[regA] = torch::bitwise_xor(_gpr[regB], _gpr[regC]);
    }
};

class NOOP: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers&, status_registers&, counter&, const std::vector<float>&) const override {
        /* NOOP */
    }
};

class HALT: public Instruction {
    void execute(input_registers&, output_registers&, general_purpose_registers&, status_registers&, counter&, const std::vector<float>&) const override {
        throw program_halted();
    }
};

#endif //INSTRUCTIONS_HPP
