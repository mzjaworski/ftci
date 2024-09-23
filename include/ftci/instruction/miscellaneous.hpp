#ifndef MISCELLANEOUS_HPP
#define MISCELLANEOUS_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::miscellaneous {

    struct NOOP: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) override;
    };

    struct HALT: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) override;
    };

}

#endif
