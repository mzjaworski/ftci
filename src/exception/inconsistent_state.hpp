#ifndef INCONSISTENT_STATE_HPP
#define INCONSISTENT_STATE_HPP

#include <stdexcept>

namespace mz::ftci::exception {

    struct inconsistent_state: public std::runtime_error {
        explicit inconsistent_state(const std::string& what): std::runtime_error(what) {}
        ~inconsistent_state() override = default;
    };

}

#endif
