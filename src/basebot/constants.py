"""Protocol and unit constants. NOT risk limits: those live in config/risk.yaml.

This is the one module exempt from the no-numeric-literals guardrail. A guardrail
test rejects any name here that looks like a limit (max/min/limit/pct/threshold...).
"""

from __future__ import annotations

# ---- units ------------------------------------------------------------------
SECONDS_PER_MINUTE = 60
MS_PER_SECOND = 1000

# ---- EVM / ABI encoding ---------------------------------------------------------
HEX_BASE = 16
WORD_HEX_CHARS = 64  # one 32-byte ABI word
ADDRESS_HEX_CHARS = 40
WORD_BITS = 256
UINT8_RANGE = 256  # ERC-20 decimals is a uint8
Q96 = 2**96

BASE_CHAIN_ID = 8453
BASE_CHAIN_ID_STR = "8453"
DEXSCREENER_CHAIN = "base"
GECKO_NETWORK = "base"

NULL_ADDRESS = "0x0000000000000000000000000000000000000000"
DEAD_ADDRESS = "0x000000000000000000000000000000000000dead"
BURN_ADDRESSES = frozenset({NULL_ADDRESS, DEAD_ADDRESS})

# 4-byte function selectors (keccak256(signature)[:4]), verified against Base mainnet.
SEL_GET_RESERVES = "0x0902f1ac"  # getReserves() -> (uint112, uint112, uint32)   [UniV2, Aerodrome]
SEL_SLOT0 = (
    "0x3850c7bd"  # slot0() -> (uint160 sqrtPriceX96, int24 tick, ...)     [UniV3, Slipstream]
)
SEL_LIQUIDITY = "0x1a686502"  # liquidity() -> uint128                              [CL pools]
SEL_TOKEN0 = "0x0dfe1681"
SEL_TOKEN1 = "0xd21220a7"
SEL_STABLE = "0x22be3de1"  # stable() -> bool                                       [Aerodrome]
SEL_DECIMALS = "0x313ce567"

# ---- protocol unit conversions ------------------------------------------------------
GOPLUS_FRACTION_TO_PERCENT = 100  # GoPlus reports taxes as fractions (0.05 = 5%)
TOP_HOLDER_COUNT = 10  # definition of the 'top-10 holders' concentration metric
SNAPSHOT_LEGS = 2  # DexScreener and Base RPC are fetched in parallel

# ---- Multicall3 (same address on every EVM chain) ---------------------------------
MULTICALL3 = "0xca11bde05977b3631167028862be2a173976ca11"
SEL_AGGREGATE3 = "0x82ad56cb"  # aggregate3((address,bool,bytes)[])
WORD_BYTES = 32
CALL3_HEAD_WORDS = 3  # (target, allowFailure, offset-to-bytes)
RESULT3_HEAD_WORDS = 2  # (success, offset-to-bytes)

# ---- HTTP ----------------------------------------------------------------------------
HTTP_TOO_MANY_REQUESTS = 429
HTTP_SERVER_ERROR = 500
DECIMAL_BASE = 10  # token amounts are scaled by 10**decimals
JSONRPC_REVERT_CODE = 3
FIXTURE_KEY_DIGEST_CHARS = 16
ERROR_SNIPPET_CHARS = 200
