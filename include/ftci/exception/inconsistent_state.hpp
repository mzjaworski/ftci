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
