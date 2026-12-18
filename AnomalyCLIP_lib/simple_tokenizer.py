# 导入 gzip，用于读取压缩的 BPE 词表文件（.txt.gz）
import gzip
# 导入 html，用于反转义 HTML 实体（如 &amp; → &）
import html
# 导入 os，用于拼接词表文件路径
import os
# 导入 lru_cache，用作无参函数的缓存装饰器（缓存函数返回值）
from functools import lru_cache

# 导入 ftfy，用于修复乱码/错误编码的文本
import ftfy
# 导入 regex（第三方增强正则库），支持 \p{L} 等 Unicode 属性类
import regex as re


# 用 lru_cache 缓存：函数无参、结果稳定，避免重复拼接路径
@lru_cache()
def default_bpe():
    # 返回与本文件同目录下的 bpe_simple_vocab_16e6.txt.gz 的绝对路径
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_simple_vocab_16e6.txt.gz")


# 用 lru_cache 缓存：无参、结果稳定，只需构造一次映射表
@lru_cache()
def bytes_to_unicode():
    # 文档字符串（原文保留，解释为何需要字节↔unicode 映射）
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    The reversible bpe codes work on unicode strings.
    This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.
    When you're at something like a 10B token dataset you end up needing around 5K for decent coverage.
    This is a signficant percentage of your normal, say, 32K bpe vocab.
    To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
    And avoids mapping to whitespace/control characters the bpe code barfs on.
    """
    # 可视字符区,ord(c) 取字符的码点：'!' - '~'（33~126）+ '¡' - '¬'（161~172）+ '®' - 'ÿ'（174~255）
    # 文本先 utf-8 编码成字节，遇到不在词表里的字节就用 byte_encoder 换成一个可见字符再切 BPE。
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    # 复制一份作为对应的 unicode 码点列表（初始与 bs 相同）
    cs = bs[:]
    # 计数器，用于给"未映射字节"分配新的 unicode 码点
    n = 0
    # 遍历全部 256 个字节值
    for b in range(2**8):
        # 若该字节不在上面的可视区
        if b not in bs:
            # 把它追加进 bs（保持 256 个全量）
            bs.append(b)
            # 给它分配一个从 256 开始的 unicode 码点
            cs.append(2**8+n)
            # 计数器递增
            n += 1
    # 把码点列表转成字符列表
    cs = [chr(n) for n in cs]
    # 返回 "字节值 → 字符" 的字典
    return dict(zip(bs, cs))


# 定义获取"相邻符号对"的函数：用于 BPE 合并
def get_pairs(word):
    # 文档字符串（原文保留）
    """Return set of symbol pairs in a word.
    Word is represented as tuple of symbols (symbols being variable-length strings).
    """
    # 初始化空集合
    pairs = set()
    # 前一个符号初始化为第一个符号
    prev_char = word[0]
    # 从第二个符号开始遍历
    for char in word[1:]:
        # 把 (前一个, 当前) 加入集合
        pairs.add((prev_char, char))
        # 更新前一个符号
        prev_char = char
    # 返回所有相邻对
    return pairs


# 定义基础文本清洗：修复编码 + HTML 反转义 + 去首尾空白
def basic_clean(text):
    # 用 ftfy 修复乱码（如 mojibake）
    text = ftfy.fix_text(text)
    # 做两遍 HTML 反转义（处理 &amp;amp; 这类嵌套转义）
    text = html.unescape(html.unescape(text))
    # 去掉首尾空白并返回
    return text.strip()


# 定义空白清洗：把连续空白压成单个空格
def whitespace_clean(text):
    # 用正则把任意长度的空白替换成单个空格
    text = re.sub(r'\s+', ' ', text)
    # 去掉首尾空格
    text = text.strip()
    # 返回结果
    return text


# 定义 CLIP 用的 BPE 分词器
class SimpleTokenizer(object):
    # 构造函数：bpe_path 默认指向包内词表
    def __init__(self, bpe_path: str = default_bpe()):
        # 构造字节 → unicode 字符的映射
        self.byte_encoder = bytes_to_unicode()
        # 反向映射：字符 → 字节
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        # 读入 gzip 压缩的 BPE merges 文件并解码为字符串
        merges = gzip.open(bpe_path).read().decode("utf-8").split('\n')
        # 第 0 行是版本头，截取前 48894 行（49152-256-2+1）
        merges = merges[1:49152-256-2+1]
        # 每行按空格切成 tuple，如 ('Ġ', 't')
        merges = [tuple(merge.split()) for merge in merges]
        # 初始词表 = 全部 256 个字节对应的 unicode 字符
        vocab = list(bytes_to_unicode().values())
        # 给每个基础字符再加一个带 </w> 的版本（表示词尾）
        vocab = vocab + [v+'</w>' for v in vocab]
        # 把每个 merge 合并后的字符串加入词表
        for merge in merges:
            vocab.append(''.join(merge))
        # 追加两个特殊 token
        vocab.extend(['<|startoftext|>', '<|endoftext|>'])
        # 构造 token → id 的编码表；zip：迭代器，产出例如 ("<|startoftext|>", 0), ("'<|endoftext|>", 1)
        self.encoder = dict(zip(vocab, range(len(vocab))))
        # 反向 id → token 解码表
        self.decoder = {v: k for k, v in self.encoder.items()}
        # merge 规则 → 优先级 rank（rank 越小越先合并）
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        # BPE 缓存：token → 合并后字符串，特殊 token 直接恒等
        self.cache = {'<|startoftext|>': '<|startoftext|>', '<|endoftext|>': '<|endoftext|>'}
        # 预编译切词正则：<|startoftext|>特殊 token、<|endoftext|>特殊 token、's 't 're 've 'm 'll 'd英语缩写后缀、[\p{L}]+ 连续字母、[\p{N}]单个数字、[^\s\p{L}\p{N}]+除空白/字母/数字外的连续字符
        self.pat = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""", re.IGNORECASE)

    # 定义 BPE 核心：对单个 token（词）做贪心合并
    def bpe(self, token):
        # 命中缓存直接返回
        if token in self.cache:
            return self.cache[token]
        # 把词拆成字符元组，并给最后一个字符加上 </w>（标记词尾）
        word = tuple(token[:-1]) + ( token[-1] + '</w>',)
        # 获取所有相邻字符对
        pairs = get_pairs(word)

        # 若没有相邻对（单字符词）
        if not pairs:
            # 直接返回"字符 + </w>"
            return token+'</w>'

        # 无限循环，每轮合并优先级最高的相邻对
        while True:
            # 从所有相邻对中找 bpe_ranks 最小的（最高优先级）
            bigram = min(pairs, key = lambda pair: self.bpe_ranks.get(pair, float('inf')))
            # 若最高优先级的对也不在规则表里（无可用规则）
            if bigram not in self.bpe_ranks:
                # 退出合并
                break
            # 解包要合并的两个符号
            first, second = bigram
            # 新词容器
            new_word = []
            # 索引指针
            i = 0
            # 遍历 word，找出所有 (first, second) 并合并
            while i < len(word):
                # 尝试找 first 在当前 i 之后第一次出现的位置
                try:
                    # 定位 first
                    j = word.index(first, i)
                    # 把 i~j 之间的符号原样拷入新词
                    new_word.extend(word[i:j])
                    # 移动 i 到 j
                    i = j
                # 若找不到 first
                except:
                    # 把剩余部分全部拷入
                    new_word.extend(word[i:])
                    # 结束
                    break

                # 若当前正好是 first 且下一个是 second
                if word[i] == first and i < len(word)-1 and word[i+1] == second:
                    # 合并成 first+second 放入新词
                    new_word.append(first+second)
                    # 跳过两个符号
                    i += 2
                # 否则
                else:
                    # 把当前符号原样放入
                    new_word.append(word[i])
                    # 前进一步
                    i += 1
            # 转成元组
            new_word = tuple(new_word)
            # 更新 word
            word = new_word
            # 若只剩 1 个符号
            if len(word) == 1:
                # 结束合并
                break
            # 否则重新计算相邻对，进入下一轮
            else:
                pairs = get_pairs(word)
        # 用空格把最终符号序列拼成字符串
        word = ' '.join(word)
        # 写入缓存
        self.cache[token] = word
        # 返回合并结果
        return word

    # 定义编码：文本 → token id 列表
    def encode(self, text):
        # token id 容器
        bpe_tokens = []
        # 先做基础清洗与空白清洗，再转小写
        text = whitespace_clean(basic_clean(text)).lower()
        # 用预编译正则切出粗粒度 token
        for token in re.findall(self.pat, text):
            # 把 token(如cat) 按 UTF-8 编码（如99, 97, 116），再逐字节映射成 unicode 字符（如'c', 'a', 't'）， ''.join(生成器)"cat"
            token = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            # 对该 token 做 BPE，切分后逐个查 id 并追加
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(' '))
        # 返回 id 列表
        return bpe_tokens

    # 定义解码：token id 列表 → 原始文本
    def decode(self, tokens):
        # 把 id 逐个还原成 token 字符串并拼接
        text = ''.join([self.decoder[token] for token in tokens])
        # 把每个 unicode 字符还原成字节 → 按 UTF-8 解码 → 把 </w> 还原成空格
        text = bytearray([self.byte_decoder[c] for c in text]).decode('utf-8', errors="replace").replace('</w>', ' ')
        # 返回文本
        return text
