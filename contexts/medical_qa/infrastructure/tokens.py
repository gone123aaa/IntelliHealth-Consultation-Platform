"""会话令牌（HS256 JWT）。

职责：
- 签发与解析会话令牌，校验签名与过期时间。

为什么不用 PyJWT：
- 运行环境里没有该依赖，而这里只需要 HS256 一个算法；为它引入一个第三方包会让
  `requirements.txt` 与既有环境产生版本耦合。实现只覆盖 HS256，**不读取令牌头里的
  `alg` 字段**，因此不存在算法混淆攻击面。
- 一旦需要 RS256 / 多发行方 / 密钥轮换，就该换成成熟库，而不是继续扩这个文件。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass


def _b64encode(raw: bytes) -> str:
    """做 base64url 编码并去掉填充。

    Args:
        raw: 原始字节。

    Returns:
        无填充的 base64url 字符串。
    """
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    """解 base64url 并补回填充。

    Args:
        text: 无填充的 base64url 字符串。

    Returns:
        原始字节。

    Raises:
        ValueError: 字符串不是合法的 base64url。
    """
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """令牌内容。

    Attributes:
        subject: 用户名。
        role: 角色。
        expires_at: 过期时间（Unix 秒）。
    """

    subject: str
    role: str
    expires_at: int


class TokenError(Exception):
    """令牌非法、被篡改或已过期。"""


def _sign(signing_input: bytes, secret: str) -> bytes:
    """计算 HS256 签名。

    Args:
        signing_input: 待签名内容。
        secret: 密钥。

    Returns:
        签名字节。
    """
    return hmac.new(secret.encode(), signing_input, hashlib.sha256).digest()


def issue_token(*, username: str, role: str, secret: str, ttl_s: int) -> str:
    """签发令牌。

    Args:
        username: 用户名。
        role: 角色。
        secret: 签名密钥。
        ttl_s: 有效期（秒）。

    Returns:
        形如 `header.payload.signature` 的令牌。
    """
    header = _b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64encode(
        json.dumps(
            {
                "sub": username,
                "role": role,
                "exp": int(time.time()) + max(1, ttl_s),
                "iat": int(time.time()),
            },
            separators=(",", ":"),
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode()
    return f"{header}.{payload}.{_b64encode(_sign(signing_input, secret))}"


def verify_token(token: str, *, secret: str, now: int | None = None) -> TokenPayload:
    """校验并解析令牌。

    Args:
        token: 待校验令牌。
        secret: 签名密钥。
        now: 当前时间（Unix 秒），测试可注入。

    Returns:
        令牌内容。

    Raises:
        TokenError: 结构非法、签名不匹配或已过期。
    """
    if not token or token.count(".") != 2:
        raise TokenError("malformed token")
    header, payload, signature = token.split(".")
    expected = _b64encode(_sign(f"{header}.{payload}".encode(), secret))
    # 常量时间比较，避免通过响应时间逐字节猜签名
    if not hmac.compare_digest(expected, signature):
        raise TokenError("bad signature")
    try:
        data = json.loads(_b64decode(payload))
    except Exception as exc:  # 结构损坏一律视为非法令牌
        raise TokenError("bad payload") from exc
    subject = data.get("sub")
    role = data.get("role")
    expires_at = data.get("exp")
    if not isinstance(subject, str) or not subject or not isinstance(role, str):
        raise TokenError("missing claims")
    if not isinstance(expires_at, int):
        raise TokenError("missing exp")
    if (now if now is not None else int(time.time())) >= expires_at:
        raise TokenError("expired")
    return TokenPayload(subject=subject, role=role, expires_at=expires_at)
