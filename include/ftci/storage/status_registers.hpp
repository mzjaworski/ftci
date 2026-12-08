//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_STATUS_REGISTERS_HPP
#define FTCI_STATUS_REGISTERS_HPP

namespace mz::ftci::storage {

    /**
     * @brief holds a condition flag in the program state.
     *
     * a custom instruction can write the flag for a later instruction to
     * read from the same state.
     */
    struct status_registers {
        bool condition_flag = false; ///< condition value, initially false
    };

}

#endif
