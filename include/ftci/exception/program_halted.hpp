//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PROGRAM_HALTED_HPP
#define FTCI_PROGRAM_HALTED_HPP

#include <stdexcept>

namespace mz::ftci::exception {

    /**
     * @brief signals an early stop while reading or executing a program.
     *
     * the context uses this signal when the selected instruction's operands
     * extend beyond the program or the program counter advances past the end.
     * it catches the exception and returns the current state.
     */
    struct program_halted: public std::runtime_error {
        /// creates the halt signal with a fixed diagnostic message.
        explicit program_halted();
        /// supports destruction through a standard exception pointer.
        ~program_halted() override = default;
    };

}

#endif
