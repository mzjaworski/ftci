//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/exception/inconsistent_state.hpp"

mz::ftci::exception::inconsistent_state::inconsistent_state(const std::string& what): std::runtime_error(what) {}
