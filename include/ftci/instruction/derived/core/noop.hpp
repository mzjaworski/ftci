#ifndef NOOP_HPP
#define NOOP_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct NOOP: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::span<const float>&) override;
    };

}

#endif
