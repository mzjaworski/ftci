//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#include "../../include/ftci/exception/program_halted.hpp"

mz::ftci::exception::program_halted::program_halted(): std::runtime_error("HALT") {}
