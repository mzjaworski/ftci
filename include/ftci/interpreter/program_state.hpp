//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_PROGRAM_STATE_HPP
#define FTCI_PROGRAM_STATE_HPP

#include "../storage/register_group.hpp"
#include "../storage/status_registers.hpp"
#include "../msc/counter.hpp"
#include "statistics.hpp"

namespace mz::ftci::interpreter {

    struct program_state {
        mz::ftci::storage::register_group _ir; // input registers
        mz::ftci::storage::register_group _gpr; // general purpose registers
        mz::ftci::storage::register_group _or; // output registers
        mz::ftci::storage::register_group _dst; // data store (any useful data not related to input data)
        mz::ftci::storage::status_registers sr; // status registers with flags (eg. handling conditionals)
        mz::ftci::msc::counter pc; // program counter
        mz::ftci::interpreter::statistics stats; // statistic tracking
    };

}

#endif
