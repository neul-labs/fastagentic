"""Tool definitions with postponed annotations for decorator tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from fastagentic import tool

if TYPE_CHECKING:
    from decimal import Decimal


class PendingOrder(BaseModel):
    price: Decimal


class Item(BaseModel):
    quantity: int


class Basket(BaseModel):
    item: Item


def register_scale_tool() -> None:
    """Register at test time so importing this module does not modify the registry."""

    @tool
    async def scale(values: list[int], factor: int = 1) -> list[int]:
        return [value * factor for value in values]


def register_partial_tools() -> None:
    """Decimal is only available to the type checker."""

    @tool
    def quote(count: int) -> Decimal:
        raise NotImplementedError

    @tool
    def discount(values: list[int], amount: Decimal) -> int:
        return sum(values) - int(amount)


def register_pending_tool() -> None:
    @tool
    def submit(count: int, order: PendingOrder) -> int:
        return count


def register_basket_tool() -> None:
    @tool
    async def total(basket: Basket, extras: list[Basket]) -> int:
        return basket.item.quantity + sum(extra.item.quantity for extra in extras)
