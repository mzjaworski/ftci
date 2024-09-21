#ifndef MISCELLANEOUS_HPP
#define MISCELLANEOUS_HPP

#include "instruction.hpp"
#include "../exception/program_halted.hpp"

namespace mz::ftci::instruction::miscellaneous {

    class NOOP: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state>, const std::vector<float>&) const override {
            /* NOOP */
        }
    };

    class HALT: public instruction {
        void execute(std::shared_ptr<mz::ftci::program_state>, const std::vector<float>&) const override {
            throw mz::ftci::exception::program_halted();
        }
    };

}

#endif
