#ifndef MEMORY_HPP
#define MEMORY_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::memory {

    class MOVIN: public instruction {
        public: // number of consumed opcodes varies for this instruction, it all depends on the input size shape
            explicit MOVIN(const size_t opcode_cost = 3): instruction(opcode_cost) {}

        private:
            void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
                const auto destination = opcodes[ps->pc++];
                const auto source = opcodes[ps->pc++];

                // fetch input matrix mapped to the specified index
                const torch::Tensor& input_matrix = ps->_ir[source];
                const auto input_shape = input_matrix.sizes();

                // handle various possible input shapes of the input register
                switch(input_shape.size()) {
                    default: {
                        // compute correct input line
                        const auto size = input_shape[0];
                        const long input_line = std::round(std::abs(opcodes[ps->pc++]));
                        ps->_gpr[destination] = input_matrix[input_line % size];
                        break;
                    }
                    case 1: {
                        // just store input matrix in the register
                        ps->_gpr[destination] = input_matrix;
                        break;
                    }
                }
            }
    };

    class MOVOUT: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto destination = opcodes[ps->pc++];
            const auto source = opcodes[ps->pc++];
            ps->_or[destination] = ps->_gpr[source];
        }
    };

    class MOVGP: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto destination = opcodes[ps->pc++];
            const auto source = opcodes[ps->pc++];
            ps->_gpr[destination] = ps->_gpr[source];
        }
    };

    class MOVCNS: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto reg = opcodes[ps->pc++];                   // Register index
            const auto value = opcodes[ps->pc++];                 // Immediate value (constant)
            ps->_gpr[reg] = torch::ones_like(ps->_gpr[reg]) * value;    // Move the immediate value to the register
        }
    };

}

#endif
