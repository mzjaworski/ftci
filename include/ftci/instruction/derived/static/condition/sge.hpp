#ifndef FTCI_SGE_HPP
#define FTCI_SGE_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SGE: public instruction { // Some Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
