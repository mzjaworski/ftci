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

    struct inconsistent_state: public std::runtime_error {
        explicit inconsistent_state(const std::string& what);
        ~inconsistent_state() override = default;
    };

}

#endif
