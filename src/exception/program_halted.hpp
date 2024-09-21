#ifndef PROGRAM_HALTED_HPP
#define PROGRAM_HALTED_HPP

#include <stdexcept>

namespace mz::ftci::exception {

    struct program_halted: public std::runtime_error {
        explicit program_halted(): std::runtime_error("HALT") {}
        ~program_halted() override = default;
    };

}

#endif
