"""
Cloumi-Text 中文词表与分词工具
基于训练数据构建的精简字符级词表
"""
import os
import json
import csv


DATA_CHARS = (
    # 标点符号（放在最前面，确保在前 512 词表内）
    "。，！？、：…～—（）""''【】《》；「」『』…——"
    " 012389ABCDEFHIKLMNOPRSTUaehilmorsuwy"
    "一万三上下不世丢两严个中丰串临为久么乐乘了于互交京亮人什仅今令以件休会传体作你使供保信停储充入全公六内再冬准减几出分利到制前办功加务动助包化北十升单占卡即压参发取口只叫可号合名吗启告和哈哪唱喜喽器四回围固国在地块型基处备复夏多大天太失套好字存季学安完实客容富对将小少屏展山峰嵌工带帮常幅幕干年序座开式当录形待很微心忙快念怎思总息意成我截户所扁手扩找拜拟持指据控推提插搭播支放数整文断新方无日早时春是晚普智曲更最月有服朗期本机来板极果查校样格案椭概模次欢歌止正气水没法洗流浮清溢满点烧片物状狗率玛珠球理生用电画畅界的看着短础硬确碌示祝离秋积程稍穆空符等答简算类线练组结绕给络编缩网考聊联能脏脑自节芯获行要见警计让训设证识话谁谢超转轮轻载输达过运通都里重量钟键长门问间闹防限随集需音顺顿频首验高龄"
    # 以下为扩展的常用中文字符（总计 ~2500 个）
    "啊阿埃挨哎唉哀皑癌蔼矮艾碍爱隘鞍氨安俺按暗岸胺案肮昂盎凹敖熬翱袄傲奥懊澳芭捌扒叭吧笆八疤巴拔跋靶把耙坝霸罢爸白柏百摆佰败拜稗斑班搬扳般颁板版扮拌伴瓣半办绊邦帮梆榜膀绑棒磅蚌镑傍谤苞胞包褒剥薄雹保堡饱宝抱报暴豹鲍爆杯碑悲卑北辈背贝钡倍狈备惫焙被奔苯本笨崩绷甭泵蹦迸逼鼻比鄙笔彼碧蓖蔽毕毙毖币庇痹闭敝弊必辟壁臂避陛鞭边编贬扁便变卞辨辩辫遍标彪膘表鳖别瘪彬斌濒滨宾摈兵冰柄丙秉饼炳病并玻菠播拨钵波博勃搏铂箔伯帛舶脖膊渤泊驳捕卜哺补埠不布步簿部怖擦猜裁材才财睬踩采彩菜蔡餐参蚕残惭惨灿苍舱仓沧藏操糙槽曹草厕策侧册测层蹭插叉茬茶查碴搽察岔差诧拆柴豺搀掺蝉馋谗缠铲产阐颤昌猖场尝常长偿肠厂敞畅唱倡超抄钞朝嘲潮巢吵炒车扯撤掣彻澈郴臣辰尘晨忱沉陈趁衬撑称城橙成呈乘程惩澄诚承逞骋秤吃痴持匙池迟弛驰耻齿侈尺赤翅斥炽充冲虫崇宠抽酬畴踌稠愁筹仇绸瞅丑臭初出橱厨躇锄雏滁除楚础储矗搐触处揣川穿椽传船喘串疮窗幢床闯创吹炊捶锤垂春椿醇唇淳纯蠢戳绰疵茨磁雌辞慈瓷词此刺赐次聪葱囱匆从丛凑粗醋簇促蹿篡窜摧崔催脆瘁粹淬翠村存寸磋撮搓措挫错搭达答瘩打大呆歹傣戴带殆代贷袋待逮怠耽担丹单郸掸胆旦氮但惮淡诞弹蛋当挡党荡档刀捣蹈倒岛祷导到稻悼道盗德得的蹬灯登等瞪凳邓堤低滴迪敌笛狄涤翟嫡抵底地蒂第帝弟递缔颠掂滇碘点典靛垫电佃甸店惦奠淀殿碉叼雕凋刁掉吊钓调跌爹碟蝶迭谍叠丁盯叮钉顶鼎锭定订丢东冬董懂动栋侗恫冻洞兜抖斗陡豆逗痘都督毒犊独读堵睹赌杜镀肚度渡妒端短锻段断缎堆兑队对墩吨蹲敦顿囤钝盾遁掇哆多夺垛躲朵跺舵剁惰堕峨蛾鹅俄额讹娥恶厄扼遏鄂饿恩而儿耳尔饵洱二贰发罚筏伐乏阀法珐藩帆番翻樊矾钒繁凡烦反返范贩犯饭泛坊芳方肪房防妨仿访纺放菲非啡飞肥匪诽吠肺废沸费芬酚吩氛分纷坟焚汾粉奋份忿愤粪丰封枫蜂峰锋风疯烽逢冯缝讽奉凤佛否夫敷肤孵扶拂辐幅氟符伏俘服浮涪福袱弗甫抚辅俯釜斧脯腑府腐赴副覆赋复傅付阜父腹负富讣附妇缚咐噶嘎该改概钙盖溉干甘杆柑竿肝赶感秆敢赣冈刚钢缸肛纲岗港杠篙皋高膏羔糕搞镐稿告哥歌搁戈鸽胳疙割革葛格蛤阁隔铬个各给根跟耕更庚羹埂耿梗工攻功恭龚供躬公宫弓巩汞拱贡共钩勾沟苟狗垢构购够辜菇咕箍估沽孤姑鼓古蛊骨谷股故顾固雇刮瓜剐寡挂褂乖拐怪棺关官冠观管馆罐惯灌贯光广逛瑰规圭硅归龟闺轨鬼诡癸桂柜跪贵刽辊滚棍锅郭国果裹过哈骸孩海氦亥害骇酣憨邯韩含涵寒函喊罕翰撼捍旱憾悍焊汗汉夯杭航壕嚎豪毫郝好耗号浩呵喝荷菏核禾和何合盒貉阂河涸赫褐鹤贺嘿黑痕很狠恨哼亨横衡恒轰哄烘虹鸿洪宏弘红喉侯猴吼厚候后呼乎忽瑚壶葫胡蝴狐糊湖弧虎唬护互沪户花哗华猾滑画划化话槐徊怀淮坏欢环桓还缓换患唤痪豢焕涣宦幻荒慌黄磺蝗簧皇凰惶煌晃幌恍谎灰挥辉徽恢蛔回毁悔慧卉惠晦贿秽会烩汇讳诲绘荤昏婚魂浑混豁活伙火获或惑霍货祸击圾基机畸稽积肌饥迹激讥鸡姬绩缉吉极棘辑籍集及急疾汲即嫉级挤几脊己蓟技冀季伎祭剂悸济寄寂计记既忌际妓继纪嘉枷夹佳家加荚颊贾甲钾假稼价架驾嫁歼监坚尖笺间煎兼肩艰奸缄茧检柬碱硷拣捡简俭剪减荐槛鉴践贱见键箭件健舰剑饯渐溅涧建僵姜将浆江疆蒋桨奖讲匠酱降蕉椒礁焦胶交郊浇骄娇嚼搅铰矫侥脚狡角饺缴绞剿教酵轿较叫窖揭接皆秸街阶截劫节桔杰捷睫竭洁结解姐戒藉芥界借介疥诫届巾筋斤金今津襟紧锦仅谨进靳晋禁近烬浸尽劲荆兢茎睛晶鲸京惊精粳经井警景颈静境敬镜径痉靖竟竞净炯窘揪究纠玖韭久灸九酒厩救旧臼舅咎就疚鞠拘狙疽居驹菊局咀矩举沮聚拒据巨具距踞锯俱句惧炬剧捐鹃娟倦眷卷绢撅攫抉掘倔爵觉决诀绝均菌钧军君峻俊竣浚郡骏喀咖卡咯开揩楷凯慨刊堪勘坎砍看康慷糠扛抗亢炕考拷烤靠坷苛柯棵磕颗科壳咳可渴克刻客课肯啃垦恳坑吭空恐孔控抠口扣寇枯哭窟苦酷库裤夸垮挎跨胯块筷侩快宽款匡筐狂框矿眶旷况亏盔岿窥葵奎魁傀馈愧溃坤昆捆困括扩廓阔垃拉喇蜡腊辣啦莱来赖蓝婪栏拦篮阑兰澜谰揽览懒缆烂滥琅榔狼廊郎朗浪捞劳牢老佬姥酪烙涝勒乐雷镭蕾磊累儡垒擂肋类泪棱楞冷厘梨犁黎篱狸离漓理李里鲤礼莉荔吏栗丽厉励砾历利傈例俐痢立粒沥隶力璃哩俩联莲连镰廉怜涟帘敛脸链恋炼练粮凉梁粱良两辆量晾亮谅撩聊僚疗燎寥辽潦了撂镣廖料列裂烈劣猎琳林磷霖临邻鳞淋凛赁吝拎玲菱零龄铃伶羚凌灵陵岭领另令溜琉榴硫馏留刘瘤流柳六龙聋咙笼窿隆垄拢陇楼娄搂篓漏陋芦卢颅庐炉掳卤虏鲁麓碌露路赂鹿潞禄录陆戮驴吕铝侣旅履屡缕虑氯律率滤绿峦挛孪滦卵乱掠略抡轮伦仑沦纶论萝螺罗逻锣箩骡裸落洛骆络妈麻玛码蚂马骂嘛吗埋买麦卖迈脉瞒馒蛮满蔓曼慢漫谩芒茫盲氓忙莽猫茅锚毛矛铆卯茂冒帽貌贸么玫枚梅酶霉煤没眉媒镁每美昧寐妹媚门闷们萌蒙檬盟锰猛梦孟眯醚靡糜迷谜弥米秘觅泌蜜密幂棉眠绵冕免勉缅缅面苗描瞄藐秒渺庙妙蔑灭民抿皿敏悯闽明螟鸣铭名命谬摸摹蘑模膜磨摩魔抹末莫墨默沫漠寞陌谋牟某拇牡亩姆母墓暮幕募慕木目睦牧穆拿哪呐钠那娜纳氖乃奶耐奈南男难囊挠脑恼闹淖呢馁内嫩能妮霓倪泥尼拟你匿腻逆溺蔫拈年碾撵捻念娘酿鸟尿捏聂孽啮镊镍涅您柠狞凝宁拧泞牛扭钮纽脓浓农弄奴努怒女暖虐疟挪懦糯诺哦欧鸥殴藕呕偶沤啪趴爬帕怕琶拍排牌徘湃派攀潘盘磐盼畔判叛乓庞旁耪胖抛咆刨炮袍跑泡呸胚培裴赔陪配佩沛喷盆砰抨烹澎彭蓬棚硼篷膨朋鹏捧碰坯砒霹批披劈琵毗啤脾疲皮匹痞僻屁譬篇偏片骗飘漂瓢票撇瞥拼频贫品聘乒坪苹萍平凭瓶评屏坡泼颇婆破魄迫粕剖扑铺仆莆葡菩蒲埔朴圃普浦谱曝瀑期欺栖戚妻七凄漆柒沏其棋奇歧畦崎脐齐旗祈祁骑起岂乞企启契砌器气迄弃汽泣讫掐恰洽牵扦钎铅千迁签仟谦乾黔钱钳前潜遣浅谴堑嵌欠歉枪呛腔羌墙蔷强抢橇锹敲悄桥瞧乔侨巧鞘撬翘峭俏窍切茄且怯窃钦侵亲秦琴勤芹擒禽寝沁青轻氢倾卿清擎晴氰情顷请庆琼穷秋丘邱球求囚酋泅趋区蛆曲躯屈驱渠取娶龋趣去圈颧权醛泉全痊拳犬券劝缺炔瘸却鹊榷确雀裙群然燃冉染瓤壤攘嚷让饶扰绕惹热壬仁人忍韧任认刃妊纫扔仍日戎茸蓉荣融熔溶容绒冗揉柔肉茹蠕儒孺如辱乳汝入褥软阮蕊瑞锐闰润若弱撒洒萨腮鳃塞赛三叁伞散桑嗓丧搔骚扫嫂瑟色涩森僧莎砂杀刹沙纱傻啥煞筛晒珊苫杉山删煽衫闪陕擅赡膳善汕扇缮墒伤商赏晌上尚裳梢捎稍烧芍勺韶少哨邵绍奢赊蛇舌舍赦摄射慑涉社设砷申呻伸身深娠绅神沈审婶甚肾慎渗声生甥牲升绳省盛剩胜圣师失狮施湿诗尸虱十石拾时什食蚀实识史矢使屎驶始式示士世柿事拭誓逝势是嗜噬适仕侍释饰氏市恃室视试收手首守寿授售受瘦兽蔬枢梳殊抒输叔舒淑疏书赎孰熟薯暑曙署蜀黍鼠属术述树束戍竖墅庶数漱恕刷耍摔衰甩帅栓拴霜双爽谁水睡税吮瞬顺舜说硕朔烁斯撕嘶思私司丝死肆寺嗣四伺似饲巳松耸怂颂送宋讼诵搜艘擞苏酥俗素速粟僳塑溯宿诉肃酸蒜算虽隋随绥髓碎岁穗遂隧祟孙损笋蓑梭唆缩琐索锁所塌他它她塔獭挞蹋踏胎苔抬台泰酞太态汰坍摊贪瘫滩坛檀痰潭谭谈坦毯袒碳探叹炭汤塘搪堂棠膛唐糖倘躺淌趟烫掏涛滔绦萄桃逃淘陶讨套特藤腾疼誊梯剔踢锑提题蹄啼体替嚏惕涕剃屉天添填田甜恬舔腆挑条迢眺跳贴铁帖厅听烃汀廷停亭庭挺艇通桐酮瞳同铜彤童桶捅筒统痛偷投头透凸秃突图徒途涂屠土吐兔湍团推颓腿蜕褪退吞屯臀拖托脱鸵陀驮驼椭妥拓唾挖哇蛙洼娃瓦袜歪外豌弯湾玩顽丸烷完碗挽晚皖惋宛婉万腕汪王亡枉网往旺望忘妄威巍微危韦违桅围唯惟为潍维苇萎委伟伪尾纬未蔚味畏胃喂魏位渭谓尉慰卫瘟温蚊文闻纹吻稳紊问嗡翁瓮挝蜗涡窝我斡卧握沃巫呜钨乌污诬屋无芜梧吾吴毋武五捂午舞伍侮坞戊雾晤物勿务悟误昔熙析西硒矽晰嘻吸锡牺稀息希悉膝夕惜熄烯溪汐犀檄袭席习媳喜铣洗系隙戏细瞎虾匣霞辖暇峡侠狭下厦夏吓掀锨先仙鲜纤咸贤衔舷闲涎弦嫌显险现献县腺馅羡宪陷限线相厢镶香箱襄湘乡翔祥详想响享项巷橡像向象萧硝霄削哮嚣销消宵淆晓小孝校肖啸笑效楔些歇蝎鞋协挟携邪斜胁谐写械卸蟹懈泄泻谢屑薪芯锌欣辛新忻心信衅星腥猩惺兴刑型形邢行醒幸杏性姓兄凶胸匈汹雄熊休修羞朽嗅锈秀袖绣墟戌需虚嘘须徐许蓄酗叙旭序畜恤絮婿绪续轩喧宣悬旋玄选癣眩绚靴薛学穴雪血勋熏循旬询寻驯巡殉汛训讯逊迅压押鸦鸭呀丫芽牙蚜崖衙涯雅哑亚讶焉咽阉烟淹盐严研蜒岩延言颜阎炎沿奄掩眼衍演艳堰燕厌砚雁唁彦焰宴谚验殃央鸯秧杨扬佯疡羊洋阳氧仰痒养样漾邀腰妖瑶摇尧遥窑谣姚咬舀药要耀椰噎耶爷野冶也页掖业叶曳腋夜液一壹医揖铱依伊衣颐夷遗移仪胰疑沂宜姨彝椅蚁倚已乙矣以艺抑易邑屹亿役臆逸肄疫亦裔意毅忆义益溢诣议谊译异翼翌绎茵荫因殷音阴姻吟银淫寅饮尹引隐印英樱婴鹰应缨莹萤营荧蝇迎赢盈影颖硬映哟拥佣臃痈庸雍踊蛹咏泳涌永恿勇用幽优悠忧尤由邮铀犹油游酉有友右佑釉诱又幼迂淤于盂榆虞愚舆余俞逾鱼愉渝渔隅予娱雨与屿禹宇语羽玉域芋郁吁遇喻峪御愈欲狱育誉浴寓裕预豫驭鸳渊冤元垣袁原援辕园员圆猿源缘远苑愿怨院曰约越跃钥岳粤月悦阅耘云郧匀陨允运蕴酝晕韵孕匝砸杂栽哉灾宰载再在咱攒暂赞赃脏葬遭糟凿藻枣早澡蚤躁噪造皂灶燥责择则泽贼怎增憎曾赠扎喳渣札轧铡闸眨栅榨咋乍炸诈摘斋宅窄债寨瞻毡詹粘沾盏斩辗崭展蘸栈占战站湛绽樟章彰漳张掌涨杖丈帐账仗胀瘴障招昭找沼赵照罩兆肇召遮折哲蛰辙者锗蔗这浙珍斟真甄砧臻贞针侦枕疹诊震振镇阵蒸挣睁征狰争怔整拯正政帧症郑证芝枝支吱蜘知肢脂汁之织职直植殖执值侄址指止趾只旨纸志挚掷至致置帜峙制智秩稚质炙痔滞治窒中盅忠钟衷终种肿重仲众舟周州洲诌粥轴肘帚咒皱宙昼骤珠株蛛朱猪诸诛逐竹烛煮拄瞩嘱主著柱助蛀贮铸筑住注祝驻抓爪拽专砖转撰赚篆桩庄装妆撞壮状椎锥追赘坠缀谆准捉拙卓桌琢茁酌啄着灼浊兹咨资姿滋淄孜紫仔籽滓子自渍字鬃棕踪宗综总纵邹走奏揍租足卒族祖诅阻组钻纂嘴醉最罪尊遵昨左佐柞做作坐座"
)


class ChineseVocab:
    """中文词表 - 字符级"""

    PAD_TOKEN = 0
    UNK_TOKEN = 1
    SOS_TOKEN = 2
    EOS_TOKEN = 3

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.char2idx = {}
        self.idx2char = {}
        self._build_vocab()

    def _build_vocab(self):
        """构建词表"""
        special = ['<pad>', '<unk>', '<sos>', '<eos>']
        for i, token in enumerate(special):
            self.char2idx[token] = i
            self.idx2char[i] = token

        idx = len(special)
        for char in DATA_CHARS:
            if char not in self.char2idx and idx < self.vocab_size:
                self.char2idx[char] = idx
                self.idx2char[idx] = char
                idx += 1

        self.vocab_size = idx

    def encode(self, text: str) -> list:
        """文本编码为token列表"""
        tokens = []
        for char in text:
            tokens.append(self.char2idx.get(char, self.UNK_TOKEN))
        return tokens

    def decode(self, tokens: list) -> str:
        """token列表解码为文本"""
        chars = []
        for tok in tokens:
            if tok in (self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN):
                continue
            chars.append(self.idx2char.get(tok, '?'))
        return ''.join(chars)

    def coverage_report(self, text: str) -> dict:
        """统计文本对词表的覆盖率"""
        total = 0
        hit = 0
        unk = 0
        for ch in text:
            total += 1
            if ch in self.char2idx:
                hit += 1
            else:
                unk += 1
        return {
            "total_chars": total,
            "in_vocab": hit,
            "unknown": unk,
            "coverage_pct": (hit / total * 100) if total > 0 else 0.0
        }

    def pad_sequence(self, tokens: list, max_len: int) -> list:
        """序列填充/截断"""
        if len(tokens) >= max_len:
            return tokens[:max_len]
        return tokens + [self.PAD_TOKEN] * (max_len - len(tokens))

    def size(self) -> int:
        return len(self.char2idx)

    def save_vocab(self, path: str):
        """导出词表为 JSON 文件，推理端必须加载此文件才能正确解码"""
        data = {
            'vocab_size': self.vocab_size,
            'idx2char': {str(k): v for k, v in self.idx2char.items()}
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def from_vocab_file(cls, path: str) -> 'ChineseVocab':
        """从 JSON 词表文件加载（训练导出的文件）"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        vocab = cls.__new__(cls)
        vocab.vocab_size = data['vocab_size']
        vocab.char2idx = {}
        vocab.idx2char = {}
        for k, v in data['idx2char'].items():
            idx = int(k)
            vocab.idx2char[idx] = v
            vocab.char2idx[v] = idx
        return vocab


class ByteVocab:
    """字节级词表（代码模型专用）：256 字节 + 4 特殊 token = 260。

    代码几乎全是 ASCII，字节级词表比中文 char 词表（~5656）小 ~22 倍，
    输出头 softmax 极小、生成极快；中文注释按 UTF-8 逐字节拆（1 字 3 token）。
    """

    PAD_TOKEN = 0
    UNK_TOKEN = 1
    SOS_TOKEN = 2
    EOS_TOKEN = 3

    def __init__(self):
        self.vocab_size = 4 + 256

    def encode(self, text: str) -> list:
        return [4 + b for b in text.encode("utf-8")]

    def decode(self, tokens: list) -> str:
        bs = bytearray()
        for t in tokens:
            if t in (self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN):
                continue
            if 4 <= t < self.vocab_size:
                bs.append(t - 4)
        return bs.decode("utf-8", errors="replace")

    def size(self) -> int:
        return self.vocab_size

    def save_vocab(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab_size": self.vocab_size, "type": "byte"}, f, ensure_ascii=False)

    @classmethod
    def from_vocab_file(cls, path: str) -> "ByteVocab":
        return cls()


class BPEVocab:
    """BPE 子词词表（字符级）：把高频相邻符号合并成子词，压缩序列长度。

    基础符号 = 语料中出现的 Unicode 字符（中文单字 + ASCII + 符号）；
    merges = 有序的 [(a,b),...] 合并规则（训练时按频率贪心生成）。
    与 ChineseVocab / ByteVocab 同接口（encode/decode/save_vocab/from_vocab_file/size），
    train.py 上层无需改动即可无缝替换。

    token id 布局：0-3 特殊 token；4..4+len(chars)-1 基础字符；
    之后按 merges 顺序为每个合并产生的新 token 分配 id。
    """

    PAD_TOKEN = 0
    UNK_TOKEN = 1
    SOS_TOKEN = 2
    EOS_TOKEN = 3

    def __init__(self, chars, merges):
        self.chars = list(chars)
        self.merges = [tuple(m) for m in merges]
        self.char2idx = {c: i + 4 for i, c in enumerate(self.chars)}
        base = 4 + len(self.chars)
        self._pair_to_id = {p: base + i for i, p in enumerate(self.merges)}
        self._unmerge = {base + i: p for i, p in enumerate(self.merges)}
        # rank 越小越早合并（训练时更早出现 = 优先级更高）
        self._rank = {p: i for i, p in enumerate(self.merges)}
        self.vocab_size = base + len(self.merges)

    def size(self) -> int:
        return self.vocab_size

    def encode(self, text: str) -> list:
        ids = [self.char2idx.get(ch, self.UNK_TOKEN) for ch in text]
        if len(ids) < 2:
            return ids
        # 贪心合并：每轮取全局 rank 最小（最早产生）的相邻 pair 合并。
        # 用「双向链表 + 最小堆」实现 O(n log n)。朴素写法每轮全序列扫描 + list
        # 切片复制是 O(n²)，1792 token 的长文本单条要 200ms 以上，编码比训练还慢。
        # rank 相同取靠左位置（与逐轮扫描的语义一致）。
        import heapq
        rank = self._rank
        pair_to_id = self._pair_to_id
        n = len(ids)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            r = rank.get((ids[i], ids[i + 1]))
            if r is not None:
                heap.append((r, i))
        heapq.heapify(heap)
        while heap:
            r, i = heapq.heappop(heap)
            j = nxt[i]
            if not alive[i] or j >= n or not alive[j]:
                continue
            if rank.get((ids[i], ids[j])) != r:      # 堆里的过期项
                continue
            ids[i] = pair_to_id[(ids[i], ids[j])]
            alive[j] = False
            nj = nxt[j]
            nxt[i] = nj
            if nj < n:
                prev[nj] = i
                r2 = rank.get((ids[i], ids[nj]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i))
            p = prev[i]
            if p >= 0:
                r2 = rank.get((ids[p], ids[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p))
        return [ids[i] for i in range(n) if alive[i]]

    def decode(self, tokens: list) -> str:
        parts = []
        for t in tokens:
            if t in (self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN):
                continue
            parts.append(self._expand(t))
        return "".join(parts)

    def _expand(self, tok: int) -> str:
        """把 token id 递归展开回原始字符（merge token 反向拆回字符对）。"""
        if tok in self._unmerge:
            a, b = self._unmerge[tok]
            return self._expand(a) + self._expand(b)
        idx = tok - 4
        if 0 <= idx < len(self.chars):
            return self.chars[idx]
        return "?"

    def fingerprint(self) -> str:
        """词表指纹：不同 chars/merges 编码结果不同，纳入磁盘缓存 key。"""
        return repr(self.merges)

    def save_vocab(self, path: str):
        data = {
            "type": "bpe",
            "vocab_size": self.vocab_size,
            "chars": self.chars,
            "merges": [list(m) for m in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def from_vocab_file(cls, path: str) -> "BPEVocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["chars"], data["merges"])


def _bytes_to_unicode() -> dict:
    """GPT-2 字节 -> 可见 unicode 字符映射（tokenizer.json 的 byte-level 约定）。"""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


# 模块级缓存：所有 HFBPEVocab 共享同一份字节映射（256 项，只读）
_B2U = _bytes_to_unicode()
_U2B = {u: b for b, u in _B2U.items()}


class HFBPEVocab:
    """HuggingFace tokenizer.json（byte-level BPE）词表，保持原始 token id。

    与 BPEVocab 的关键区别：id 完全沿用 tokenizer.json 的 vocab，不做 4..N
    重排（否则与模型 out_head 的行序错位）。用于加载 Llama / Qwen 等 HF
    权重目录自带的词表。
    """

    PAD_TOKEN = 0
    UNK_TOKEN = 1
    SOS_TOKEN = 2
    EOS_TOKEN = 3

    def __init__(self, vocab: dict, merges: list, specials=None):
        self.tok2id = {t: int(i) for t, i in vocab.items()}
        self.id2tok = {i: t for t, i in self.tok2id.items()}
        self.merges = [tuple(m) if isinstance(m, (list, tuple))
                       else tuple(str(m).split()) for m in merges]
        self._rank = {p: i for i, p in enumerate(self.merges)}
        self.b2u = _B2U
        self.u2b = _U2B
        self.specials = set(specials or ())
        self.vocab_size = (max(self.tok2id.values()) + 1) if self.tok2id else 0

    def size(self) -> int:
        return self.vocab_size

    def encode(self, text: str) -> list:
        """按 GPT-2 byte-level BPE 编码：字节→可见字符→贪心合并（堆 + 链表 O(n log n)）。"""
        if not text:
            return []
        syms = [self.b2u[b] for b in text.encode("utf-8")]
        n = len(syms)
        if n == 1:
            return [self.tok2id.get(syms[0], self.UNK_TOKEN)]
        import heapq
        rank = self._rank
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        alive = [True] * n
        heap = []
        for i in range(n - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None:
                heap.append((r, i))
        heapq.heapify(heap)
        while heap:
            r, i = heapq.heappop(heap)
            j = nxt[i]
            if not alive[i] or j >= n or not alive[j]:
                continue
            if rank.get((syms[i], syms[j])) != r:      # 堆里的过期项
                continue
            syms[i] = syms[i] + syms[j]
            alive[j] = False
            nj = nxt[j]
            nxt[i] = nj
            if nj < n:
                prev[nj] = i
                r2 = rank.get((syms[i], syms[nj]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i))
            p = prev[i]
            if p >= 0:
                r2 = rank.get((syms[p], syms[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p))
        return [self.tok2id.get(syms[i], self.UNK_TOKEN)
                for i in range(n) if alive[i]]

    def decode(self, tokens: list) -> str:
        buf = bytearray()
        for t in tokens:
            tok = self.id2tok.get(int(t))
            if not tok or tok in self.specials:
                continue
            for ch in tok:
                b = self.u2b.get(ch)
                if b is not None:
                    buf.append(b)
        return bytes(buf).decode("utf-8", errors="replace")

    @classmethod
    def from_tokenizer_json(cls, path: str) -> "HFBPEVocab":
        """解析 tokenizer.json；非 BPE（如 Unigram/SentencePiece）显式拒绝。"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        model = data.get("model") or {}
        kind = model.get("type")
        if kind != "BPE":
            raise NotImplementedError(
                f"暂不支持 tokenizer 类型 {kind}（当前仅 byte-level BPE）")
        vocab = dict(model.get("vocab") or {})
        merges = model.get("merges") or []
        if not merges:
            raise NotImplementedError("tokenizer.json 缺少 merges，无法做 BPE 编码")
        specials = set()
        for item in (data.get("added_tokens") or []):
            content, idx = item.get("content"), item.get("id")
            if content is not None and idx is not None:
                vocab.setdefault(content, int(idx))
                specials.add(content)
        return cls(vocab, merges, specials)


def token_bytes(vocab, tok: int) -> bytes:
    """单个 token 对应的 UTF-8 字节；特殊 token / 越界返回 b""。

    字节层是约束解码（structured.py）与增量解码的共同底座：一个 token 可能
    只是某个 UTF-8 字符的一部分，只有字节才能无损表达。
    """
    v = vocab
    tok = int(tok)
    if isinstance(v, ByteVocab):
        return bytes((tok - 4,)) if 4 <= tok < v.vocab_size else b""
    if isinstance(v, HFBPEVocab):
        text = v.id2tok.get(tok)
        if not text or text in v.specials:
            return b""
        return bytes(v.u2b[c] for c in text if c in v.u2b)
    if tok in (0, 2, 3):          # PAD / SOS / EOS
        return b""
    try:
        return v.decode([tok]).encode("utf-8")
    except Exception:
        return b""


class IncrementalDecoder:
    """token 流 -> 文本增量（流式解码专用，避免每步全量 decode 的 O(n²)）。

    字节级词表（ByteVocab / HFBPEVocab）的单个 token 可能只是某个 UTF-8
    字符的一部分，因此保留不完整尾部字节，等后续 token 补齐；字符级词表
    （ChineseVocab / BPEVocab）的 token 恒为完整字符。
    """

    def __init__(self, vocab):
        self.vocab = vocab
        self.pending = b""

    def feed(self, tok: int) -> str:
        self.pending += self._bytes(tok)
        buf = self.pending
        if not buf:
            return ""
        # 从长到短找可安全解码的前缀；尾部 1~3 字节可能是不完整字符
        for cut in range(len(buf), -1, -1):
            try:
                text = buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            if cut == len(buf):
                self.pending = b""
                return text
            if len(buf) - cut <= 3:
                self.pending = buf[cut:]
                return text
            # 残尾超过 3 字节说明混入非法字节：整段 replace 掉，保证持续推进
            self.pending = b""
            return buf.decode("utf-8", errors="replace")
        return ""

    def feed_many(self, tokens) -> str:
        return "".join(self.feed(t) for t in tokens)

    def _bytes(self, tok: int) -> bytes:
        """单个 token 对应的 UTF-8 字节；特殊 token 返回空。"""
        return token_bytes(self.vocab, tok)


def build_vocab_from_data(data_path: str, max_vocab: int = 512) -> ChineseVocab:
    """从数据构建词表（按 DATA_CHARS 顺序）

    关键：字符 ID 必须与 ChineseVocab(N) 一致，保证训练和推理映射相同。
    - 当 max_vocab <= 388（固件词表大小）时，包含 ALL DATA_CHARS 字符
    - 当 max_vocab > 388 时，仅包含数据中出现过的字符（节省空间）
    """
    # 统计数据中的字符
    char_freq = {}
    if os.path.exists(data_path):
        if data_path.endswith('.jsonl'):
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        for c in obj.get('input', '') + obj.get('output', ''):
                            char_freq[c] = char_freq.get(c, 0) + 1
        elif data_path.endswith('.csv'):
            with open(data_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for c in row.get('input', '') + row.get('output', ''):
                        char_freq[c] = char_freq.get(c, 0) + 1

    data_chars = set(char_freq.keys())

    # 手动构建 vocab
    vocab = ChineseVocab.__new__(ChineseVocab)
    vocab.char2idx = {}
    vocab.idx2char = {}

    special = ['<pad>', '<unk>', '<sos>', '<eos>']
    for i, token in enumerate(special):
        vocab.char2idx[token] = i
        vocab.idx2char[i] = token

    firmware_vocab = 388  # 固件 chinese_vocab.h 的 VOCAB_SIZE
    idx = len(special)
    for char in DATA_CHARS:
        if idx >= max_vocab:
            break
        if max_vocab <= firmware_vocab:
            # 固件兼容模式：包含 ALL chars（无论是否在数据中出现），保持 ID 对齐
            if char not in vocab.char2idx:
                vocab.char2idx[char] = idx
                vocab.idx2char[idx] = char
                idx += 1
        else:
            # 大词表模式：仅包含数据中出现过的字符
            if char in data_chars and char not in vocab.char2idx:
                vocab.char2idx[char] = idx
                vocab.idx2char[idx] = char
                idx += 1

    vocab.vocab_size = idx

    # 追加所有数据中出现但 DATA_CHARS 遗漏的字符（如 -, ., 4, 6, Q, V, p 等）
    # 按 Unicode 码点排序：data_chars 是 set，直接遍历会因哈希随机导致词表 ID 跨进程漂移
    for char in sorted(data_chars):
        if char not in vocab.char2idx and idx < max_vocab:
            vocab.char2idx[char] = idx
            vocab.idx2char[idx] = char
            idx += 1
    vocab.vocab_size = idx

    return vocab


if __name__ == '__main__':
    vocab = ChineseVocab()
    print(f"词表大小: {vocab.size()}")

    test_text = "你好，我是Cloumi"
    encoded = vocab.encode(test_text)
    print(f"\n编码测试: '{test_text}'")
    print(f"  token数: {len(encoded)}")
    print(f"  解码: {vocab.decode(encoded)}")
