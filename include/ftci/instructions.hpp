#ifndef INSTRUCTIONS_HPP
#define INSTRUCTIONS_HPP

// core instructions required by the system to operate
#include "instruction/derived/core/noop.hpp"
#include "instruction/derived/core/halt.hpp"
#include "instruction/derived/core/movcns.hpp"
#include "instruction/derived/core/movgp.hpp"
#include "instruction/derived/core/movin.hpp"
#include "instruction/derived/core/movout.hpp"

// conditional instructions
#include "instruction/derived/condition/aeq.hpp"
#include "instruction/derived/condition/age.hpp"
#include "instruction/derived/condition/agt.hpp"
#include "instruction/derived/condition/ale.hpp"
#include "instruction/derived/condition/alt.hpp"
#include "instruction/derived/condition/seq.hpp"
#include "instruction/derived/condition/sge.hpp"
#include "instruction/derived/condition/sgt.hpp"
#include "instruction/derived/condition/sle.hpp"
#include "instruction/derived/condition/slt.hpp"

// branching
#include "instruction/derived/branch/je.hpp"
#include "instruction/derived/branch/jne.hpp"

// remaining
#include "instruction/derived/add.hpp"
#include "instruction/derived/bxor.hpp"
#include "instruction/derived/lxor.hpp"
#include "instruction/derived/mul.hpp"
#include "instruction/derived/sub.hpp"

#endif
