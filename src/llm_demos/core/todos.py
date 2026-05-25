from __future__ import annotations


class TodoStore:
    def __init__(self) -> None:
        self._items: dict[int, dict[str, object]] = {}
        self._next_id = 1

    def list(self) -> list[dict[str, object]]:
        return list(self._items.values())

    def create(self, title: str, done: bool = False) -> dict[str, object]:
        item = {"id": self._next_id, "title": title, "done": done}
        self._items[self._next_id] = item
        self._next_id += 1
        return item

    def update(self, item_id: int, title: str | None = None, done: bool | None = None) -> dict[str, object] | None:
        item = self._items.get(item_id)
        if item is None:
            return None
        if title is not None:
            item["title"] = title
        if done is not None:
            item["done"] = done
        return item

    def delete(self, item_id: int) -> bool:
        return self._items.pop(item_id, None) is not None


todo_store = TodoStore()

