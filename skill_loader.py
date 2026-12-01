import yaml  # PyYAML 第三方库，在这里把 SKILL.md 顶部的 YAML 解析成字典。
from pathlib import Path  # Python 标准库，在这里用来查找和读取技能文件。

class SkillLoader:
    # 把 SKILL.md 拆成顶部的元数据字典和下面的正文。

    # 保存技能目录，创建空的技能字典，然后扫描目录。
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: dict[str, dict[str, str]] = {}
        self.scan()


    @staticmethod
    def parse_frontmatter(text: str) -> tuple[dict, str]:
        lines = text.splitlines(keepends=True)

        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text

        closing_index = None
        for index, line in enumerate(lines[1:], start=1):
            if line.rstrip("\r\n") == "---":
                closing_index = index
                break

        if closing_index is None:
            return {}, text

        frontmatter = "".join(lines[1:closing_index])
        body = "".join(lines[closing_index + 1:]).strip()

        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}

        if not isinstance(metadata, dict):
            metadata = {}

        return metadata, body

    
    # 扫描技能目录，把每个技能的名称、描述和完整文件内容存进字典。
    def scan(self) -> None:
        self.skills.clear()

        if not self.skills_dir.exists():
            return

        skills_root = self.skills_dir.resolve()

        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            if not manifest.is_file():
                continue

            if not manifest.resolve().is_relative_to(skills_root):
                continue

            content = manifest.read_text(encoding="utf-8")
            metadata, body = self.parse_frontmatter(content)

            raw_name = metadata.get("name")
            if isinstance(raw_name, str):
                name = raw_name.strip()
            else:
                name = ""

            if not name:
                name = manifest.parent.name

            raw_description = metadata.get("description")
            if isinstance(raw_description, str):
                description = raw_description.strip()
            else:
                description = ""

            if not description:
                description = body.split("\n", 1)[0]

            description = " ".join(description.lstrip("# ").split())

            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }
            

    # 把每个技能的名称和描述整理成一行，供系统提示词使用。
    def catalog(self) -> str:
        if not self.skills:
            return "（未找到可用技能）"

        lines = []
        for skill in self.skills.values():
            name = skill["name"]
            description = skill["description"]
            lines.append(f"- {name}：{description}")

        return "\n".join(lines)

    # 按技能名返回完整的 SKILL.md，找不到时列出可用名称。
    def load(self, name: str) -> str:
        skill = self.skills.get(name)
        if skill is not None:
            return skill["content"]

        available = ", ".join(self.skills) or "无"
        return f"未找到技能「{name}」。可用技能：{available}"
