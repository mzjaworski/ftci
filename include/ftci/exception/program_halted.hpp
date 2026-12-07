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

    struct program_halted: public std::runtime_error {
        explicit program_halted();
        ~program_halted() override = default;
    };

}

#endif
