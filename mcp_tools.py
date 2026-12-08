from collections.abc import Callable  # 标注可以调用的工具处理函数。
import re

from contextlib import ExitStack  # 集中管理连接和后台线程的关闭。

from anyio.from_thread import start_blocking_portal  # 让同步代码调用后台的异步方法。
from mcp import Client, StdioServerParameters  # 创建 MCP 客户端并描述服务启动命令。


class MCPConnection:
    # 按传入的启动命令连接服务，并保存服务提供的工具定义。
    def __init__(self, command: str, args: list[str]) -> None:
        server = StdioServerParameters(command=command, args=args)

        with ExitStack() as stack:
            self._portal = stack.enter_context(start_blocking_portal())
            connection = self._portal.wrap_async_context_manager(Client(server))
            self._client = stack.enter_context(connection)
            self.tools = self._portal.call(self._list_tools)
            self._stack = stack.pop_all()

    # 读取服务提供的全部工具，并转换成现有工具池认识的格式。
    async def _list_tools(self) -> list[dict]:
        tools = []
        cursor = None

        while True:
            page = await self._client.list_tools(cursor=cursor)
            for tool in page.tools:
                tools.append({
                    "name": tool.name,
                    "description": tool.description or "",
                    "inputSchema": tool.input_schema,
                })

            cursor = page.next_cursor
            if cursor is None:
                return tools

    # 通过已建立的 MCP 连接调用工具，并把返回结果转成字符串。
    def call_tool(self, tool_name: str, args: dict) -> str:
        result = self._portal.call(self._client.call_tool, tool_name, args)
        return result.model_dump_json(by_alias=True, exclude_none=True)

    # 关闭 MCP 会话，再结束运行异步代码的后台线程。
    def close(self) -> None:
        self._stack.close()



# 按服务名保存启动命令和参数，由用户填写。
MCP_SERVER_CONFIGS: dict[str, tuple[str, list[str]]] = {}

# 按服务名保存已经建立的 MCP 连接。
mcp_clients: dict[str, MCPConnection] = {}


# 从配置读取启动命令，连接 MCP 服务并返回发现的工具名称。
def connect_mcp(name: str) -> str:
    if name in mcp_clients:
        return f"MCP 服务 {name} 已经连接。"

    config = MCP_SERVER_CONFIGS.get(name)
    if config is None:
        available = ", ".join(MCP_SERVER_CONFIGS) or "无"
        return f"未配置 MCP 服务 {name}。已配置的服务：{available}。"

    command, args = config
    try:
        connection = MCPConnection(command, args)
    except Exception as error:
        return f"连接 MCP 服务 {name} 失败：{error}"

    mcp_clients[name] = connection

    tool_names = []
    for definition in connection.tools:
        tool_names.append(definition["name"])

    return f"已连接 MCP 服务 {name}。发现的工具：{', '.join(tool_names) or '无'}。"

# 匹配字母、数字、下划线和短横线以外的字符。
MCP_NAME_DISALLOWED = re.compile(r"[^A-Za-z0-9_-]")


# 把名称里不允许的字符替换为下划线。
def normalize_mcp_name(name: str) -> str:
    normalized = MCP_NAME_DISALLOWED.sub("_", name)
    if not normalized:
        raise ValueError("MCP 名称不能为空。")

    return normalized


# 组合服务名和工具名，生成模型用来调用的工具名。
def mcp_tool_name(server_name: str, tool_name: str) -> str:
    safe_server = normalize_mcp_name(server_name)
    safe_tool = normalize_mcp_name(tool_name)
    name = f"mcp__{safe_server}__{safe_tool}"

    if len(name) > 64:
        raise ValueError(f"MCP 工具名超过 64 个字符：{name}")

    return name

# 生成一个处理函数，让它记住指定的服务和原始工具名。
def make_mcp_handler(server: MCPConnection, tool_name: str) -> Callable[..., str]:
    # 把模型传来的参数收进字典，交给 MCP 客户端执行。
    def handle(**kwargs) -> str:
        return server.call_tool(tool_name, kwargs)

    return handle


# 由程序决定各个 MCP 工具是否需要用户确认。
MCP_HOST_POLICY: dict[tuple[str, str], str] = {

}

# 保存最新一轮组装出的 MCP 工具名和对应权限。
mcp_tool_policies: dict[str, str] = {}


# 把已连接的 MCP 工具加入工具池，并生成对应的处理函数和权限。
def assemble_tool_pool(
    base_tools: list[dict],
    base_handlers: dict[str, Callable[..., object]],
) -> tuple[list[dict], dict[str, Callable[..., object]]]:
    global mcp_tool_policies

    tools = base_tools.copy()
    handlers = base_handlers.copy()
    policies: dict[str, str] = {}

    used_names = set(handlers)
    for definition in tools:
        used_names.add(definition["name"])

    for server_name, server in mcp_clients.items():
        for definition in server.tools:
            raw_name = definition["name"]
            name = mcp_tool_name(server_name, raw_name)

            if name in used_names:
                raise ValueError(f"MCP 工具名冲突：{name}")

            schema = definition.get("inputSchema")
            if not isinstance(schema, dict) or schema.get("type") != "object":
                raise ValueError(f"MCP 工具 {name} 的参数规则无效。")

            tools.append({
                "name": name,
                "description": definition.get("description", ""),
                "input_schema": schema,
            })
            handlers[name] = make_mcp_handler(server, raw_name)
            policies[name] = MCP_HOST_POLICY.get((server_name, raw_name), "confirm")
            used_names.add(name)

    mcp_tool_policies = policies
    return tools, handlers


