#ifndef LOGIC_HPP
#define LOGIC_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::logic {

    class LXOR: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[ps->pc++];   // Destination register
            const auto regB = opcodes[ps->pc++];   // First source register
            const auto regC = opcodes[ps->pc++];   // Second source register
            ps->_gpr[regA] = torch::logical_xor(ps->_gpr[regB], ps->_gpr[regC]);
        }
    };

    class BXOR: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const auto regA = opcodes[ps->pc++];   // Destination register
            const auto regB = opcodes[ps->pc++];   // First source register
            const auto regC = opcodes[ps->pc++];   // Second source register
            ps->_gpr[regA] = torch::bitwise_xor(ps->_gpr[regB], ps->_gpr[regC]);
        }
    };

}

#endif
