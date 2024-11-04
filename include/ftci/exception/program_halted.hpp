#ifndef FTCI_PROGRAM_HALTED_HPP
#define FTCI_PROGRAM_HALTED_HPP

#include <stdexcept>

namespace mz::ftci::exception {

    struct program_halted: public std::runtime_error {
        explicit program_halted();
        ~program_halted() override = default;
    };

}

#endif
