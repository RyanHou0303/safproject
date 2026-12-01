import heapq
from dataclasses import dataclass
import databento as db
"""
MboMsg(
    instrument_id=12345,
    order_id=1001,
    action='A',
    side='B',
    price=100000000000,
    size=10,
    ts_event=1735829100000000000,
    flags=LAST (128),
    sequence=1
)
"""
@dataclass
class Order:
    """One resting order's side, integer price, and remaining shares.

    Example: Order(side="B", price=100_000_000_000, size=10).
    The order ID is the key in OrderBook.orders, not a field here.
    """

    side:str
    price:int
    size:int

F_LAST = 128
class OrderBook:
    """Current state for one source, not a history of completed orders.

    orders: {1001: Order("B", 100_000_000_000, 10),
             1002: Order("B", 100_000_000_000, 20),
             2001: Order("A", 100_020_000_000, 50)}
    bids:   {100_000_000_000: 30}  # 10 + 20 shares.
    asks:   {100_020_000_000: 50}
    See docs/code_examples.md for a consistent multi-order example.
    """

    def __init__(self)->None:
        self.orders:dict[int,Order]={}#{orderid:Order}
        self.bids:dict[int,int]={}#{price:size}
        self.asks:dict[int,int]={}
        self._book_key:tuple[int,int]|None=None
        # Heaps of level prices (bids negated) with lazy deletion, so the best
        # quote costs O(log levels) instead of scanning every level. Deep books
        # (NVDA keeps ~10k levels) made max()/min() over the dicts dominate replay.
        self._bid_heap:list[int]=[]
        self._ask_heap:list[int]=[]

    def _update_level(self,side:str,price:int,change:int)->None:
        levels = self.bids if side =="B" else self.asks
        old_size = levels.get(price,0)
        new_size = old_size+change
        if new_size == 0:
            levels.pop(price, None)
        else:
            levels[price] = new_size
            if old_size == 0:  # new level: register its price (stale entries are skipped later)
                heapq.heappush(self._bid_heap if side == "B" else self._ask_heap, -price if side == "B" else price)

    def _best(self, heap:list[int], levels:dict[int,int], sign:int) -> int:
        """Top of a lazy-deletion heap, dropping prices whose level is gone."""
        while sign * heap[0] not in levels:
            heapq.heappop(heap)
        price = sign * heap[0]
        if len(heap) > 4 * len(levels) + 64:  # compact when stale entries pile up
            heap[:] = [sign * p for p in levels]
            heapq.heapify(heap)
        return price

    def apply(self,record:db.MBOMsg):
        """Apply one raw record; return a quote only at a complete boundary.

        Output example: {"bid_price": 100_000_000_000, "bid_size": 30,
                         "ask_price": 100_020_000_000, "ask_size": 50}.
        Returns None without F_LAST or without both book sides.
        Raw prices stay in integer units; sizes are shares.
        """

        book_key = (int(record.publisher_id),int(record.instrument_id))
        if self._book_key is None:
            self._book_key= book_key
        action = str(record.action)
        order_id = int(record.order_id)
        side = str(record.side)
        price = int(record.price)
        size = int(record.size)
        F_last = int(record.flags)

        if action =="R":
            self.orders.clear()
            self.bids.clear()
            self.asks.clear()
            self._bid_heap.clear()
            self._ask_heap.clear()
        elif action =="A":
            self.orders[order_id] = Order(side, price, size)
            self._update_level(side, price, size)
        elif action =="C":
            order = self.orders.get(order_id)
            self._update_level(order.side, order.price, -size)
            order.size -= size
            if order.size == 0:
                    del self.orders[order_id]
        elif action == "M":
            order = self.orders.get(order_id)
            if order is None:
                    raise ValueError(f"Unknown order: {order_id}")
            self._update_level(order.side, order.price, -order.size)
            self.orders[order_id] = Order(side, price, size)
            self._update_level(side, price, size)
        elif action in {"T", "F", "N"}:
            pass

        if not int(record.flags) & F_LAST:
            return None

        return self.quote()

    def quote(self) -> dict[str, int] | None:
        """Read current levels; only F_LAST states are public completed quotes.

        Replay may also use this internally before a complete Nasdaq source
        message, to derive its pre-message reference without a stale group quote.
        """
        if not self.bids or not self.asks:
            return None

        best_bid = self._best(self._bid_heap, self.bids, -1)
        best_ask = self._best(self._ask_heap, self.asks, 1)
        return {
            "bid_price": best_bid,
            "bid_size": self.bids[best_bid],
            "ask_price": best_ask,
            "ask_size": self.asks[best_ask],
        }
