//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_INCONSISTENT_STATE_HPP
#define FTCI_INCONSISTENT_STATE_HPP

#include <stdexcept>

namespace mz::ftci::exception {

    /// signals that an instruction left the program counter at a different position.
    struct inconsistent_state: public std::runtime_error {
        /**
         * @brief creates an exception describing the inconsistent state.
         * @param what diagnostic message returned by what()
         */
        explicit inconsistent_state(const std::string& what);
        /// supports destruction through a standard exception pointer.
        ~inconsistent_state() override = default;
    };

}

#endif
