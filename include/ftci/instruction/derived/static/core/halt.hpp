#ifndef FTCI_HALT_HPP
#define FTCI_HALT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct HALT: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) override;
    };

}

#endif
