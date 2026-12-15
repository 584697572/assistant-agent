import json  # 在任务列表和磁盘上的 JSON 文本之间转换。
import os  # 取得进程编号，并用写好的临时文件替换正式存档。
import secrets  # 生成随机的定时任务编号。
import threading  # 创建线程锁和停止信号，并取得当前线程编号。
from collections.abc import Callable  # 标注检查待办事件和执行对话的回调函数。
from dataclasses import (
    asdict,  # 把任务对象转换成可写入 JSON 的字典。
    dataclass,  # 根据字段定义自动生成 CronJob 的初始化方法。
)
from datetime import datetime  # 取得本地时间，判断任务是否到点。
from pathlib import Path  # 构建存档路径并读写任务文件。


# 保存一条定时任务的执行时间、提示词和交付状态。
@dataclass
class CronJob:
    id: str  # 定时任务编号，用于查询和取消任务。
    cron: str  # 依次指定分钟、小时、日期、月份和星期的触发规则。
    prompt: str  # 到点后交给主 Agent 的任务说明。
    recurring: bool  # 是否重复执行，一次性任务在确认交付后移除。
    durable: bool  # 是否写入磁盘，供程序重启后恢复。
    pending_delivery: bool = False  # 已到点，尚未确认模型收到这次任务。
    last_fired: str | None = None  # 上次触发的分钟，避免同一分钟重复入队。


# 保存需要跨重启保留的定时任务的 JSON 文件路径。
DURABLE_PATH = Path.cwd() / ".scheduled_tasks.json"

# 内存中的全部定时任务，包括未到点的任务和已经到点但还未确认交付的任务。
scheduled_jobs: dict[str, CronJob] = {}

# 保护任务记录和存档操作，允许同一个线程重复获取这把锁。
cron_lock = threading.RLock()

# 保存已经到点、等待交给 Agent 的定时任务。
cron_queue: list[CronJob] = []


# 判断时间里的一个数字是否匹配 Cron 表达式的一个字段。
def _cron_field_matches(field: str, value: int) -> bool:
    if field == "*":
        return True

    if field.startswith("*/"):
        step = int(field[2:])
        return value % step == 0

    if "," in field:
        for part in field.split(","):
            if _cron_field_matches(part.strip(), value):
                return True
        return False

    if "-" in field:
        start, end = field.split("-", 1)
        return int(start) <= value <= int(end)

    return value == int(field)


# 判断一个具体时间是否匹配整条 Cron 表达式。
def cron_matches(cron_expr: str, moment: datetime) -> bool:
    fields = cron_expr.split()
    if len(fields) != 5:
        return False

    minute, hour, day, month, weekday = fields

    # 分钟、小时、月份三项都必须匹配。
    if not _cron_field_matches(minute, moment.minute):
        return False
    if not _cron_field_matches(hour, moment.hour):
        return False
    if not _cron_field_matches(month, moment.month):
        return False

    # Python 用 0 表示星期一，这里用 0 表示星期日。
    cron_weekday = (moment.weekday() + 1) % 7
    day_matches = _cron_field_matches(day, moment.day)
    weekday_matches = _cron_field_matches(weekday, cron_weekday)

    # 日期和星期只有一项受限时看那一项，两项都受限时满足其中一项即可。
    if day == "*":
        return weekday_matches
    if weekday == "*":
        return day_matches
    return day_matches or weekday_matches


# 校验单个 Cron 字段，合法时返回 None，有问题时返回错误说明。
def _validate_cron_field(field: str, minimum: int, maximum: int) -> str | None:
    if field == "*":
        return None

    if field.startswith("*/"):
        step = field[2:]
        if not step.isdecimal() or int(step) <= 0:
            return f"步长必须是正整数：{field}"
        return None

    if "," in field:
        for part in field.split(","):
            error = _validate_cron_field(part.strip(), minimum, maximum)
            if error is not None:
                return error
        return None

    if "-" in field:
        start, end = field.split("-", 1)
        if not start.isdecimal() or not end.isdecimal():
            return f"范围的两端必须是数字：{field}"

        start_value = int(start)
        end_value = int(end)

        if start_value > end_value:
            return f"范围的起点不能大于终点：{field}"

        if start_value < minimum or end_value > maximum:
            return f"范围 {field} 超出允许区间 {minimum}–{maximum}。"

        return None

    if not field.isdecimal():
        return f"无法识别的字段：{field}"

    value = int(field)
    if value < minimum or value > maximum:
        return f"数字 {value} 超出允许区间 {minimum}–{maximum}。"

    return None


# 校验完整的 Cron 表达式，返回第一处错误，全部合法时返回 None。
def validate_cron(cron_expr: str) -> str | None:
    fields = cron_expr.split()
    if len(fields) != 5:
        return f"Cron 表达式需要 5 个字段，实际有 {len(fields)} 个。"

    field_rules = [
        ("分钟", 0, 59),
        ("小时", 0, 23),
        ("日期", 1, 31),
        ("月份", 1, 12),
        ("星期", 0, 6),
    ]

    for field, rule in zip(fields, field_rules):
        name, minimum, maximum = rule
        error = _validate_cron_field(field, minimum, maximum)
        if error is not None:
            return f"{name}：{error}"

    return None


# 将需要跨重启保留的定时任务写入 JSON 文件。
def save_durable_jobs() -> None:
    with cron_lock:
        payload = []
        for job in scheduled_jobs.values():
            if job.durable:
                payload.append(asdict(job))

        # 在同一个目录先写临时文件，写完后再替换旧存档。
        temporary = DURABLE_PATH.with_name(
            f"{DURABLE_PATH.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )

        try:
            text = json.dumps(payload, ensure_ascii=False, indent=2)
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, DURABLE_PATH)
        finally:
            temporary.unlink(missing_ok=True)


# 从磁盘恢复定时任务，并把尚未交付的任务重新加入队列。
def load_durable_jobs() -> None:
    if not DURABLE_PATH.exists():
        return

    try:
        text = DURABLE_PATH.read_text(encoding="utf-8")
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError("存档内容必须是一个 JSON 列表。")
    except (OSError, ValueError) as error:
        print(f"[定时任务] 无法读取存档：{error}")
        return

    loaded = 0
    with cron_lock:
        for item in payload:
            try:
                job = CronJob(**item)

                error = validate_cron(job.cron)
                if error is not None:
                    raise ValueError(error)

                if not job.id.startswith("cron_"):
                    raise ValueError("任务 ID 必须以 cron_ 开头。")

                if not job.prompt.strip():
                    raise ValueError("任务提示词不能为空。")
            except (TypeError, ValueError, AttributeError) as error:
                print(f"[定时任务] 跳过无效任务：{error}")
                continue

            scheduled_jobs[job.id] = job
            if job.pending_delivery:
                cron_queue.append(job)
            loaded += 1

    if loaded:
        print(f"[定时任务] 已恢复 {loaded} 条任务。")


# 生成一个当前还未被使用的定时任务 ID。
def new_cron_id() -> str:
    for _ in range(100):
        job_id = f"cron_{secrets.token_hex(4)}"
        if job_id not in scheduled_jobs:
            return job_id

    raise RuntimeError("无法生成可用的定时任务 ID。")


# 校验并登记定时任务，按 durable 的设置决定是否保存到磁盘。
def schedule_job(
    cron: str,
    prompt: str,
    recurring: bool = True,
    durable: bool = True,
) -> CronJob | str:
    error = validate_cron(cron)
    if error is not None:
        return error

    if not prompt.strip():
        return "任务提示词不能为空。"

    with cron_lock:
        job = CronJob(
            id=new_cron_id(),
            cron=cron,
            prompt=prompt,
            recurring=recurring,
            durable=durable,
        )
        scheduled_jobs[job.id] = job

        try:
            if durable:
                save_durable_jobs()
        except Exception:
            scheduled_jobs.pop(job.id, None)
            raise

    print(f"[定时任务] 已登记 {job.id}：{cron} → {prompt[:60]}")
    return job


# 取消指定的定时任务，并移除队列里尚未交付的同一任务。
def cancel_job(job_id: str) -> str:
    with cron_lock:
        job = scheduled_jobs.get(job_id)
        if job is None:
            return f"找不到定时任务 {job_id}。"

        # 取消时要同时更新登记表和待交付队列，存档失败时两者一起恢复。
        previous_queue = cron_queue.copy()
        scheduled_jobs.pop(job_id)

        remaining_jobs = []
        for queued_job in cron_queue:
            if queued_job.id != job_id:
                remaining_jobs.append(queued_job)
        cron_queue[:] = remaining_jobs

        try:
            if job.durable:
                save_durable_jobs()
        except Exception:
            scheduled_jobs[job_id] = job
            cron_queue[:] = previous_queue
            raise

    print(f"[定时任务] 已取消 {job_id}")
    return f"已取消定时任务 {job_id}。"


# 在持有 cron_lock 时标记任务已到期，保存状态后将它入队。
def _enqueue_due_job(job: CronJob, minute_marker: str) -> None:
    old_pending = job.pending_delivery
    old_last_fired = job.last_fired

    job.pending_delivery = True
    job.last_fired = minute_marker

    try:
        if job.durable:
            save_durable_jobs()
    except Exception:
        job.pending_delivery = old_pending
        job.last_fired = old_last_fired
        raise

    cron_queue.append(job)


# 检查当前时间，把符合规则且本分钟尚未触发的任务放进队列。
def poll_due_jobs(moment: datetime) -> None:
    minute_marker = moment.strftime("%Y-%m-%d %H:%M")

    with cron_lock:
        for job in scheduled_jobs.values():
            try:
                if job.pending_delivery or job.last_fired == minute_marker:
                    continue

                if cron_matches(job.cron, moment):
                    _enqueue_due_job(job, minute_marker)
                    print(f"[定时任务] 已到期 {job.id}：{job.prompt[:60]}")
            except Exception as error:
                print(f"[定时任务] 检查或入队失败 {job.id}：{error}")


# 取出当前队列中的所有到期任务，并清空原队列。
def consume_cron_queue() -> list[CronJob]:
    with cron_lock:
        jobs = list(cron_queue)
        cron_queue.clear()

    return jobs


# 确认任务已交付，并在保存失败时恢复任务状态和队列。
def acknowledge_cron_jobs(jobs: list[CronJob]) -> None:
    # 记下任务对象和原来的交付状态，写入磁盘失败时需要恢复它们。
    changed = []
    needs_save = False

    with cron_lock:
        for delivered in jobs:
            job = scheduled_jobs.get(delivered.id)
            if job is None:
                continue

            changed.append((job, job.pending_delivery))
            if job.durable:
                needs_save = True

            # 周期任务等下次触发，一次性任务从登记表移除。
            if job.recurring:
                job.pending_delivery = False
            else:
                scheduled_jobs.pop(job.id)

        try:
            if needs_save:
                save_durable_jobs()
        except Exception:
            # 请求模型期间可能又有其他任务到点，保留新任务并避免重复入队。
            queued_ids = set()
            for queued_job in cron_queue:
                queued_ids.add(queued_job.id)

            for job, old_pending in changed:
                scheduled_jobs[job.id] = job
                job.pending_delivery = old_pending
                if job.id not in queued_ids:
                    cron_queue.append(job)
                    queued_ids.add(job.id)
            raise


# 把尚未确认交付的任务放回队列，供下一轮重试。
def restore_cron_jobs(jobs: list[CronJob]) -> None:
    with cron_lock:
        queued_ids = set()
        for queued_job in cron_queue:
            queued_ids.add(queued_job.id)

        # 队列被取走之后，用户可能已取消任务，以当前的登记表为准。
        for taken_job in jobs:
            job = scheduled_jobs.get(taken_job.id)
            if job is None:
                continue

            job.pending_delivery = True
            if job.id not in queued_ids:
                cron_queue.append(job)
                queued_ids.add(job.id)


# 判断当前是否还有定时任务正在队列中等待交付。
def has_cron_queue() -> bool:
    with cron_lock:
        return bool(cron_queue)


# 登记定时任务，把生成的任务 ID 或校验错误返回给模型。
def run_schedule_cron(
    cron: str,
    prompt: str,
    recurring: bool = True,
    durable: bool = True,
) -> str:
    result = schedule_job(cron, prompt, recurring, durable)
    if isinstance(result, str):
        return f"登记失败：{result}"

    return f"已登记定时任务 {result.id}：{result.cron} → {result.prompt}"


# 列出当前已登记的定时任务，每条任务占一行。
def run_list_crons() -> str:
    with cron_lock:
        jobs = list(scheduled_jobs.values())

    if not jobs:
        return "当前没有定时任务。"

    lines = []
    for job in jobs:
        if job.recurring:
            frequency = "周期"
        else:
            frequency = "一次性"

        if job.durable:
            storage = "跨重启保留"
        else:
            storage = "仅本次运行"

        lines.append(
            f"{job.id}：{job.cron} → {job.prompt[:60]} "
            f"[{frequency}，{storage}]"
        )

    return "\n".join(lines)


# 大约每秒检查一次到期任务，收到停止信号后结束循环。
def cron_scheduler_loop(stop_event: threading.Event) -> None:
    while not stop_event.wait(1.0):
        poll_due_jobs(datetime.now())


# 有待处理的事件且 Agent 空闲时，启动一轮自动处理。
def queue_processor_loop(
    stop_event: threading.Event,
    agent_lock: threading.Lock,
    run_scheduled_turn: Callable[[], None],
    *,
    has_pending_work: Callable[[], bool] = has_cron_queue,
) -> None:
    while not stop_event.wait(0.2):
        try:
            if not has_pending_work():
                continue

            # 主线程正在处理用户提问时，本轮先跳过，下一轮再检查。
            if not agent_lock.acquire(blocking=False):
                continue

            try:
                # 从第一次检查到拿到锁之间，主线程可能已经取走了这些事件。
                if has_pending_work():
                    run_scheduled_turn()
            finally:
                agent_lock.release()
        except Exception as error:
            print(f"[自动回合] 检查或执行失败：{error}")
