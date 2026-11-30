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
SEL_BALANCE_OF = "0x70a08231"  # balanceOf(address) -> uint256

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

# ---- pool fees and concentrated-liquidity math -------------------------------------
SEL_FACTORY = "0xc45a0155"  # factory()
SEL_FEE = "0xddca3f43"  # fee() -> uint24 pips (1e-6)              [CL pools]
SEL_TICK_SPACING = "0xd0c93a7c"  # tickSpacing() -> int24          [CL pools]
SEL_TICK_BITMAP = "0x5339c296"  # tickBitmap(int16) -> uint256
SEL_TICKS = "0xf30dba93"  # ticks(int24) -> (uint128 gross, int128 net, ...)
SEL_GET_FEE = "0xcc56b2c5"  # Aerodrome PoolFactory.getFee(address,bool) -> bps

UNISWAP_V2_FACTORY = "0x8909dc15e40173ff4699343b6eb8132c65e18ec6"
AERODROME_FACTORY = "0x420dd381b31aef6683db6b902084cb0ffece40da"
UNISWAP_V2_FEE_BPS = 30  # protocol constant: 0.30% on every Uniswap v2 swap

PIPS_PER_BPS = 100  # CL fee() is in hundredths of a basis point
BPS_PER_UNIT = 10_000
BITMAP_WORD_BITS = 256  # ticks per tickBitmap word (compressed)
TICK_BASE = 1.0001  # price(tick) = 1.0001 ** tick
EMA_ALPHA_NUMERATOR = 2  # EMA smoothing: alpha = 2 / (span + 1)
GECKO_MINUTE_AGGREGATES = (1, 5, 15)  # supported minute aggregates for OHLCV
GECKO_OHLCV_PAGE = 1000  # bars per OHLCV request (API page size)
V2_RESERVE_SIDES = 2  # pool liquidity is split across two reserves

# ---- display / summarization for reports and the brain's context ------------------
USD_DP = 2  # decimal places for USD amounts
RATIO_DP = 3  # decimal places for rates, probabilities and weights
ADDRESS_PREVIEW_CHARS = 10
TOP_REFUSALS_SHOWN = 10
ALERT_TIMEOUT_SECONDS = 10  # webhook delivery timeout (operational, not a risk limit)
HOURS_PER_DAY = 24
ERRORS_SHOWN = 5  # error messages kept in health files and alert details

# ---- Uniswap v4 (singleton PoolManager; pools are 32-byte ids) ---------------------
V4_POOL_ID_CHARS = 66  # "0x" + 64 hex
V4_POOL_MANAGER = "0x498581ff718922c3f8e6a244956af099b2652b2b"
V4_STATE_VIEW = "0xa3c0c9b65bad0b08107aa264b0f3db444b867a71"
V4_POSITION_MANAGER = "0x7c5f5a4bbd8fd63184577525326123b519429bdc"
V4_QUOTER = "0x0d5e0f971ed27fbff6c2837bf31316121532048d"
SEL_V4_GET_SLOT0 = (
    "0xc815641c"  # StateView.getSlot0(bytes32) -> (sqrtPriceX96, tick, protocolFee, lpFee)
)
SEL_V4_GET_LIQUIDITY = "0xfa6793d5"  # StateView.getLiquidity(bytes32)
SEL_V4_POOL_KEYS = "0x86b6be7d"  # PositionManager.poolKeys(bytes25) -> PoolKey
SEL_V4_QUOTE_EXACT_IN = (
    "0xaa9d21cb"  # V4Quoter.quoteExactInputSingle(((c0,c1,fee,ts,hooks),bool,uint128,bytes))
)
V4_DYNAMIC_FEE_FLAG = 0x800000  # PoolKey.fee with this bit set: fee set by the hook
V4_POOL_KEY_PREFIX_BYTES = 25  # PositionManager indexes keys by the first 25 bytes of the id
V4_POOL_KEY_WORDS = 5  # currency0, currency1, fee, tickSpacing, hooks
V4_QUOTE_PARAM_WORDS = 8  # PoolKey (5) + zeroForOne + exactAmount + hookData offset
NATIVE_ETH = "0x0000000000000000000000000000000000000000"  # v4 currency for native ETH
NATIVE_ETH_DECIMALS = 18
V4_SLOT0_LP_FEE_INDEX = 3  # getSlot0 returns (sqrtPriceX96, tick, protocolFee, lpFee)
SIDES_PER_ROUND_TRIP = 2  # a round trip is a buy and a sell

# ---- regime agent: units and protocol facts -------------------------------------------
SECONDS_PER_HOUR = 3600
LIQUIDITY_ANCHOR_BLOCKS = 250_000  # spacing of real block timestamps read to map time->block
LIQUIDITY_REFINE_PASSES = 4  # refine block guesses at most this many times per run
RPC_HISTORY_CHUNK = 50  # historical eth_calls per batch() call (split further by max_batch)
TELEGRAM_TEXT_CHARS = 4000  # Telegram caps a message at 4096 characters
TELEGRAM_TIMEOUT_SECONDS = 10
