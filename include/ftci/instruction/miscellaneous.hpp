#ifndef MISCELLANEOUS_HPP
#define MISCELLANEOUS_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction::miscellaneous {

    class NOOP: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) override;
    };

    class HALT: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state>, const std::vector<float>&) override;
    };

}

#endif
