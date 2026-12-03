"""登录与会话：把账号表、令牌与 Cookie 串起来。

职责：
- 校验账号密码并签发令牌。
- 从请求 Cookie 还原会话，供路由依赖使用。

边界：
- 账号来自配置文件，密码明文；令牌为自实现的 HS256。这两点都是**内部演示的取舍**，
  公网部署前必须替换（见 `docs/07` 的范围变更记录）。
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass

from contexts.medical_qa.infrastructure.accounts import ROLE_LABELS, AccountBook, parse_accounts
from contexts.medical_qa.infrastructure.config import Settings
from contexts.medical_qa.infrastructure.tokens import TokenError, issue_token, verify_token

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Session:
    """一次已认证的会话。

    Attributes:
        username: 登录名。
        role: `user` 或 `admin`。
    """

    username: str
    role: str

    @property
    def is_admin(self) -> bool:
        """是否为管理员。

        Returns:
            True 表示管理员。
        """
        return self.role == "admin"

    @property
    def role_label(self) -> str:
        """返回角色的中文名。

        Returns:
            中文角色名。
        """
        return ROLE_LABELS.get(self.role, self.role)


class AuthService:
    """账号校验与令牌签发。

    Attributes:
        _book: 账号表。
        _secret: 签名密钥。
        _ttl_s: 令牌有效期。
    """

    def __init__(self, settings: Settings) -> None:
        """初始化。

        Args:
            settings: 运行配置。
        """
        self._book = AccountBook(parse_accounts(settings.auth_users.get_secret_value()))
        secret = settings.auth_jwt_secret.get_secret_value().strip()
        if not secret:
            # 没配密钥也要能跑起来，但必须让运维看到：重启会让所有会话失效
            secret = secrets.token_urlsafe(32)
            logger.warning("AUTH_JWT_SECRET is empty; using an ephemeral secret (sessions will not survive restart)")
        self._secret = secret
        self._ttl_s = settings.auth_token_ttl_s
        if not self._book.configured:
            logger.warning("AUTH_USERS is empty or malformed; every login will fail")

    @property
    def configured(self) -> bool:
        """是否有可登录账号。

        Returns:
            True 表示至少配置了一个账号。
        """
        return self._book.configured

    def login(self, username: str, password: str) -> str | None:
        """校验密码并签发令牌。

        Args:
            username: 登录名。
            password: 明文密码。

        Returns:
            成功时返回令牌；失败返回 None。
        """
        account = self._book.authenticate(username, password)
        if account is None:
            return None
        return issue_token(
            username=account.username,
            role=account.role,
            secret=self._secret,
            ttl_s=self._ttl_s,
        )

    def session(self, token: str | None) -> Session | None:
        """解析令牌得到会话。

        Args:
            token: Cookie 中的令牌，可能为空。

        Returns:
            有效会话；令牌缺失、被篡改或过期时返回 None。
        """
        if not token:
            return None
        try:
            payload = verify_token(token, secret=self._secret)
        except TokenError:
            return None
        # 账号被从配置里删掉后，旧令牌立即失效
        if self._book.get(payload.subject) is None:
            return None
        return Session(username=payload.subject, role=payload.role)
